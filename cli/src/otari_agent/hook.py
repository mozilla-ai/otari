"""`otari hook`, `otari hook setup` and the `otari guardrails` group: the agent-side half of Agent Guardrails.

Reads one hook payload from a supported coding agent, collects the evidence it
names, composes the repository's own guardrail files, evaluates them in
process and answers in the harness's own exit-code protocol. No server and no
credential are involved. See cli/docs/agent-guardrails.md.
"""

import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import click
import yaml

from otari_agent.claude_code_paths import claude_user_settings_path
from otari_agent.domain.check import _MAX_COMMAND_COMPARISONS, _MAX_COMMAND_WORK, PolicyCheckError, check_policy
from otari_agent.domain.definitions import GateDefinition, bounded, definition_digest
from otari_agent.domain.evaluators import (
    _basename,
    _command_segments,
    _contains_run,
    _without_git_global_options,
    any_path_matches,
    is_path_glob_token,
    matched_changed_paths,
    tokenize_commands,
    tokenize_phrase,
    tokenize_phrases,
)
from otari_agent.domain.policy import (
    MAX_POLICY_FILES,
    PolicyError,
    PolicyFile,
    compose_policy,
    parse_policy,
    parse_policy_file,
)
from otari_agent.domain.types import (
    CheckVerdict,
    CommandGate,
    CommandIfChangedGate,
    EvidenceScope,
    GateResult,
    GateSpec,
    JudgeGate,
    JudgeVerdict,
    Outcome,
    PathGate,
    PolicySpec,
    RunsAt,
    VerifierGate,
    by_priority,
)
from otari_agent.domain.validation import validate_policy
from otari_agent.report import CheckReport, GateReport, ModelUsage, enqueue, reports_content

# What a judge or verifier gate's caller-observed outcome may be
# (domain.types.JudgeVerdict.outcome); the gate runners produce it as a plain
# string and the verdicts they build are typed.
_VerdictOutcome = Literal["pass", "fail", "error"]

# Claude Code's own edit tools and the tool_input field naming their target.
_HOOK_EDIT_TOOL_PATH_FIELDS = {"Edit": "file_path", "Write": "file_path", "NotebookEdit": "notebook_path"}

# Claude Code's whole-file read tool and the tool_input field naming its
# target. Deliberately only Read: Grep and Glob return matching lines and file
# names rather than whole contents, and reading one line through a narrow
# pattern is the mitigation a secret gate's own message should recommend, so
# gating them would refuse the workaround. Codex has no entry here because it
# has no read tool: its reads go through the shell, where they are already
# `pre_tool_use.command` evidence.
_HOOK_READ_TOOL_PATH_FIELDS = {"Read": "file_path"}

# Claude Code's shell tool and the tool_input field naming the command it is
# about to run. A PreToolUse call for this tool is the only evidence a
# command gate gets before the command runs; see cli/docs/agent-guardrails.md.
_HOOK_COMMAND_TOOL_FIELDS = {"Bash": "command"}

# Codex hook-dispatches its own shell tool under the same canonical name
# Claude Code uses ("Bash"; confirmed against openai/codex's own
# HookToolName), plus, once a turn runs through Code Mode, "code_mode_exec":
# a freeform JS snippet that can wrap any number of tools.exec_command()/
# tools.apply_patch() calls rather than naming a single command ("exec" is
# also accepted, in case a build reports the pre-canonicalization name). That
# whole snippet is kept as "the command" here rather than parsed apart: a
# forbidden phrase a command gate looks for still matches wherever it
# appears in it, and Code Mode's own PreToolUse dispatch is not complete yet
# (openai/codex#23411), so there is no reliable per-argument shape to parse
# even if it were worth the fragility.
_HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS = {
    "claude-code": _HOOK_COMMAND_TOOL_FIELDS,
    "codex": {"Bash": "command", "code_mode_exec": "command", "exec": "command"},
    # pi's own lowercase built-in tool names, with pi-native tool_input.
    "pi": {"bash": "command"},
}

# pi's edit/write/read tools name their target in `path` (absolute, or
# relative to cwd). The pi-otari extension forwards pi's own tool_input
# unchanged, so these are keyed by pi's lowercase tool names.
_PI_EDIT_TOOL_PATH_FIELDS = {"edit": "path", "write": "path"}
_PI_READ_TOOL_PATH_FIELDS = {"read": "path"}


# The Unicode spaces pi rewrites to a plain space in a tool's path (pi-coding-agent's utils/paths.ts).
_PI_PATH_UNICODE_SPACES = re.compile("[\u00a0\u2000-\u200a\u202f\u205f\u3000]")
# A shell-style drive path (`/c/...`, `/mnt/c/...`, `/cygdrive/c/...`) pi opens as `C:\...` on Windows.
_PI_WINDOWS_SHELL_PATH = re.compile(r"/(?:mnt/|cygdrive/)?([a-z])(?:/(.*))?", re.IGNORECASE | re.DOTALL)


def _hook_pi_normalize_path(target: Any, harness: str) -> Any:
    """The path pi's read, edit and write tools actually open, so a gate sees that and not the alias.

    Mirrors pi's own `normalizePath` (pi-coding-agent's utils/paths.ts): Unicode spaces become plain
    spaces, one leading `@` is stripped (so `@.env` opens `.env`), on Windows a shell-style drive path
    becomes a drive path, `~`, `~/...` and on Windows `~\\...` expand to the home directory, and a
    `file://` URL with no host or a local one becomes its path. `~name` is left alone, as pi leaves
    it, and an expansion that fails keeps the original so the hook fails open.
    """
    if harness != "pi" or not isinstance(target, str):
        return target
    path = _PI_PATH_UNICODE_SPACES.sub(" ", target)
    path = path.removeprefix("@")
    if sys.platform == "win32" and path.startswith("/") and not path.startswith("//") and "\\" not in path:
        drive = _PI_WINDOWS_SHELL_PATH.fullmatch(path)
        if drive is not None:
            path = f"{drive.group(1).upper()}:\\{(drive.group(2) or '').replace('/', '\\')}"
    if path == "~" or path.startswith("~/") or (sys.platform == "win32" and path.startswith("~\\")):
        try:
            home = Path.home()
        except RuntimeError:
            return target
        return str(home if path == "~" else home / path[2:])
    if path.startswith("file://"):
        parsed = urllib.parse.urlparse(path)
        # A URL's host is case-insensitive; Node's fileURLToPath, which pi uses, accepts any spelling of
        # localhost as local.
        if parsed.netloc.lower() in ("", "localhost"):
            return urllib.request.url2pathname(parsed.path)
    return path


# Codex's own edit tool, sharing Claude Code's apply_patch envelope
# convention: unlike Edit/Write, tool_input carries no bare file_path;
# "command" holds the whole patch text, and the path(s) it touches are named
# on the envelope's own header lines instead (_hook_extract_patch_paths).
_CODEX_PATCH_TOOL_NAME = "apply_patch"
# A rename is its own two-line shape, not a fourth header verb: "*** Update
# File: <old path>" immediately followed by "*** Move to: <new path>",
# neither one alone naming where the file ends up.
_PATCH_HEADER_RE = re.compile(r"^\*\*\* (?:(?:Add|Update|Delete) File|Move to): (.+)$", re.MULTILINE)


def _hook_evidence_paths(target: str, repo: Path, root: Path) -> list[str]:
    """Repo-relative spellings of a tool's declared target: the name asked for, and the file reached.

    Two candidates, because a symlink makes those different questions and a
    gate needs both answered.

    The lexical spelling is what a policy author wrote a glob against: `.env`
    is `.env` whatever it points at. Resolving first, and only, is what let a
    `.env` symlinked outside the repo escape every glob naming it, since the
    resolved path then sits outside the root and the whole check was
    abandoned. That is the ordinary layout where a checkout's `.env` points at
    a shared or home secrets file, so it failed open in exactly the case the
    rule was written for (CWE-59).

    The resolved spelling catches the other direction, which the lexical one
    cannot: an innocuous name aliased to a real secret.

    Either may land outside the repo, and one that does is dropped rather than
    abandoning the collection: a policy can only name paths inside the repo,
    but the other spelling is often still nameable. An empty list means
    neither was, and there is genuinely nothing for a gate to match.

    as_posix() throughout (via `_guardrails_relative_to`), not str(): a
    forbidden glob is a repo-relative POSIX path and the evaluator splits it
    on "/", so a WindowsPath's native "docs\\foo.md" spelling matches
    nothing, and that failure is silent and open too.
    """
    requested = Path(target)
    # normpath, not resolve: it collapses "." and ".." lexically, which is what
    # keeps a link's own name intact. Anchored to `repo`, the call's own
    # working directory, so a relative target does not silently resolve
    # against this process's cwd instead.
    lexical = Path(os.path.normpath(requested if requested.is_absolute() else repo / requested))
    candidates = [
        relative
        for candidate in (lexical, lexical.resolve())
        if (relative := _guardrails_relative_to(candidate, root)) is not None
    ]
    return list(dict.fromkeys(candidates))


def _hook_extract_patch_paths(patch_text: str) -> list[str]:
    """Target path(s) named in an apply_patch envelope's own header lines.

    One apply_patch call can touch several files, each named on its own
    "*** Add/Update/Delete File: <path>" header line; order-preserving and
    de-duplicated, since a policy gate cares about the set of touched paths,
    not how many headers happened to name each one. A rename's own "*** Move
    to: <path>" line is matched too, alongside the "Update File:" line naming
    its old path that always precedes one: both the vacated and the landed-on
    path are evidence a path gate could care about, and reporting
    only one would silently miss whichever gate is scoped to the other.
    """
    seen: dict[str, None] = {}
    for match in _PATCH_HEADER_RE.finditer(patch_text):
        path = match.group(1).strip()
        if path:
            seen[path] = None
    return list(seen)


# Mirrors the evaluator's own per-command bound
# (otari_agent.domain.check's _MAX_COMMAND_LENGTH), which raises
# `PolicyCheckError` on anything over it. A longer command is submitted as
# pieces within this cap (`_prepare_hook_commands`), so the tail is still
# checked and the whole check does not fail open.
_HOOK_MAX_COMMAND_LENGTH = 4096

# Mirror otari_agent.domain.check's own _MAX_COMMANDS/_MAX_TOTAL_COMMAND_CHARS,
# for the same reason _HOOK_MAX_COMMAND_LENGTH does: splitting one command
# into pieces does not bound the total. A Stop event submits every Bash
# command the whole session ran, not the single command a PreToolUse call
# would carry, so reaching this aggregate is a real, not pathological,
# outcome of a long session with several long commands (501 commands of
# `_HOOK_MAX_COMMAND_LENGTH` each already clears 2,000,000 characters). Left
# unbounded, the evaluator raises on the whole check, and that failure is
# total: it takes every gate in the policy with it, path included, not just
# the command-evidence ones.
_HOOK_MAX_COMMANDS = 10_000
_HOOK_MAX_TOTAL_COMMAND_CHARS = 2_000_000
_HOOK_MAX_RAW_COMMAND_CHARS = 8_000_000

# The oversized-argument check compares every path-glob phrase token against an
# argument before any piece is yielded, so the limits above, which bound piece
# generation, do not account for it: ten thousand distinct glob phrases against
# five hundred oversized arguments is five million comparisons. Budgeted at the
# evaluator's own comparison limit, which bounds the same shape of work.
_HOOK_MAX_PATH_GLOB_COMPARISONS = _MAX_COMMAND_COMPARISONS


_HOOK_COMMAND_PIECE_PREFIX = "'' "


class _UnrepresentableCommandToken(Exception):
    """A token cannot be represented in its original command position."""


class _GlobScanBudgetExceeded(Exception):
    """An argument left unscanned may match a glob, so it is treated as unrepresentable."""


class _PieceBudgetExceeded(Exception):
    """One run's pieces alone exceed the aggregate limits, so nothing of it can be submitted."""


class _PathGlobScan:
    """The glob-bearing phrases and their tokens, deduplicated once, and the comparisons they may spend.

    `_pieces_of_segment` compares these against an oversized argument and
    against a run of tokens a split would cut apart, both before it yields any
    piece, and a policy is free to name thousands of glob phrases while a
    command names hundreds of oversized arguments, so the work is a product the
    piece limits cannot see. A comparison is charged before it is made, past
    which the scan stops, so the budget bounds the work rather than merely
    describing it.
    """

    def __init__(self, phrases: tuple[tuple[str, ...], ...], limit: int) -> None:
        self._phrases = phrases
        self._sizes = tuple(dict.fromkeys(len(phrase) for phrase in phrases))
        self._tokens = tuple(
            dict.fromkeys(token for phrase in phrases for token in phrase if is_path_glob_token(token))
        )
        self._limit = limit
        self._remaining = limit

    def _charge(self, comparisons: int) -> None:
        self._remaining -= comparisons
        if self._remaining < 0:
            raise _GlobScanBudgetExceeded(f"the path-glob scan exceeds the {self._limit:,} comparison budget")

    def matches(self, token: str) -> bool:
        """Whether `token` matches one of the glob tokens, within the comparison budget."""
        self._charge(len(self._tokens))
        return any_path_matches(self._tokens, (token,))

    def loses_a_match(self, run: list[str], ranges: list[tuple[int, int]], *, run_index: int) -> bool:
        """Whether a glob-bearing phrase matches a window no piece holds whole.

        The ordinary overlap keeps every window of up to `overlap + 1` tokens
        together in one piece whenever it fits, so a window no piece covers is
        one the length limit split apart. Submitting the pieces would lose a
        match the whole command had, and a forbidden gate would pass on a
        command that names the file. Match the head by basename only where the
        window starts the segment, the way the evaluator does; a later window is
        preceded by the empty piece prefix and is compared from its first token.

        The pieces are built left to right, so their starts only grow, which
        makes a bisect over the starts find the last piece starting at or before
        a window. Their ends do not: a later piece can take the head prefix and
        so end earlier than the one before it, which is why the comparison is
        against the furthest end any piece up to that point reaches. The scan is
        one bisect per window; comparing every window against every piece is
        quadratic, and a long command reaches it before any limit does.
        """
        starts = [piece_start for piece_start, _ in ranges]
        reaches: list[int] = []
        furthest = 0
        for _, piece_end in ranges:
            furthest = max(furthest, piece_end)
            reaches.append(furthest)
        for size in self._sizes:
            for start in range(len(run) - size + 1):
                end = start + size
                piece = bisect_right(starts, start) - 1
                if piece >= 0 and reaches[piece] >= end:
                    continue
                self._charge(2 * sum(len(phrase) for phrase in self._phrases))
                candidate = run[start:end] if run_index == 0 and start == 0 else ["", *run[start:end]]
                if any(len(phrase) == size and _contains_run(candidate, list(phrase)) for phrase in self._phrases):
                    return True
        return False

    def could_match_head(self, head: str, following: list[str]) -> bool:
        """Whether a glob-headed phrase can match a window that starts at `head`.

        `following` is the longest run of tokens the head piece carries, so a
        longer phrase cannot sit there at all. A basename-only piece never
        matches a glob-headed phrase in command position, which is why the head
        is emitted as typed and why a head that cannot carry these tokens has to
        refuse the split only when such a phrase could actually use them.
        """
        candidate = [head, *following]
        headed = [phrase for phrase in self._phrases if phrase and is_path_glob_token(phrase[0])]
        self._charge(sum(len(phrase) for phrase in headed))
        return any(len(phrase) <= len(candidate) and _contains_run(candidate, list(phrase)) for phrase in headed)


def _bound_commands_for_submission(
    commands: Iterable[str], phrases: tuple[str, ...], report_notice: Callable[[str], None]
) -> list[str] | None:
    """Keep submitted command evidence within the evaluator's bounds,
    or submit no command evidence at all rather than an arbitrary subset of it.

    Dropping whole commands loses each one entirely: which commands survive is
    an accident of chronological order with no relationship to which one a gate
    actually cared about. A dropped forbidden command would read as a false
    pass; a dropped required one would read as a false fail. Evidence the
    caller could not submit in full is None, the same principle
    `evaluators.py`'s own module docstring already states for a missing
    evidence list altogether: a required `command`/`command_if_changed` gate
    then resolves `unknown` and blocks, rather than risking either outcome on
    data known to be incomplete.

    Consume pieces lazily so the aggregate limits also bound piece generation.
    """
    bounded_commands: list[str] = []
    total_chars = 0
    for command in commands:
        if len(bounded_commands) == _HOOK_MAX_COMMANDS:
            report_notice(
                f"session command evidence exceeds the {_HOOK_MAX_COMMANDS:,} command limit; "
                "submitting no command evidence rather than an arbitrary subset of it."
            )
            return None
        total_chars += len(command)
        if total_chars > _HOOK_MAX_TOTAL_COMMAND_CHARS:
            report_notice(
                f"session command evidence exceeds the {_HOOK_MAX_TOTAL_COMMAND_CHARS:,} character limit; "
                "submitting no command evidence rather than an arbitrary subset of it."
            )
            return None
        bounded_commands.append(command)

    if phrases:
        distinct_commands = tuple(dict.fromkeys(bounded_commands))
        comparisons = len(phrases) * len(distinct_commands)
        if comparisons > _MAX_COMMAND_COMPARISONS:
            report_notice(
                f"session command evidence requires {comparisons:,} phrase/command comparisons, over the "
                f"{_MAX_COMMAND_COMPARISONS:,} limit; submitting no command evidence."
            )
            return None

        phrase_cache = tokenize_phrases(tuple(dict.fromkeys(phrases)))
        total_phrase_tokens = sum(len(phrase_cache[phrase]) for phrase in phrases)
        segment_cache = tokenize_commands(distinct_commands)
        total_command_tokens = sum(len(segment) for segments in segment_cache.values() for segment in segments)
        work = total_phrase_tokens * total_command_tokens
        if work > _MAX_COMMAND_WORK:
            report_notice(
                f"session command evidence requires an estimated {work:,} command match operations, over the "
                f"{_MAX_COMMAND_WORK:,} limit; submitting no command evidence."
            )
            return None

    return bounded_commands


def _hook_command_phrases(spec: PolicySpec) -> tuple[str, ...]:
    """Every command phrase, counted once per gate that matches it."""
    phrases: list[str] = []
    for gate in spec.gates:
        if isinstance(gate, CommandGate):
            phrases.extend(gate.forbidden)
        elif isinstance(gate, CommandIfChangedGate):
            phrases.extend(gate.require)
    return tuple(phrases)


def _phrase_fits_in_command_limit(phrase: str) -> bool:
    """Whether `phrase` can match inside one command the evaluator will accept.

    Reserve space for the empty head when a phrase begins in the arguments.
    """
    if len(phrase) > _HOOK_MAX_COMMAND_LENGTH:
        return False
    try:
        tokens = tokenize_phrase(phrase)
    except ValueError:
        return False
    return len(_HOOK_COMMAND_PIECE_PREFIX) + len(shlex.join(tokens)) <= _HOOK_MAX_COMMAND_LENGTH


def _head_piece(head: str, tail: list[str]) -> str | None:
    """The piece that starts with `head` and then takes every `tail` token, or None if it cannot fit."""
    quoted_head = shlex.quote(head)
    selected = [quoted_head]
    total = len(quoted_head)
    for token in tail:
        quoted = shlex.quote(token)
        if total + 1 + len(quoted) > _HOOK_MAX_COMMAND_LENGTH:
            return None
        total += 1 + len(quoted)
        selected.append(quoted)
    return " ".join(selected)


def _ranges_of_run(quoted_run: list[str], *, run_index: int, overlap: int) -> Iterator[tuple[int, int, str]]:
    """The `(start, end, prefix)` slices of one run that each fit a piece, left to right."""
    start = 0
    count = len(quoted_run)
    while start < count:
        prefix = _HOOK_COMMAND_PIECE_PREFIX if run_index or start else ""
        total = len(prefix) + len(quoted_run[start])
        if total > _HOOK_MAX_COMMAND_LENGTH:
            raise _UnrepresentableCommandToken("an argument cannot fit with its command piece prefix")
        end = start + 1
        while end < count and total + 1 + len(quoted_run[end]) <= _HOOK_MAX_COMMAND_LENGTH:
            total += 1 + len(quoted_run[end])
            end += 1
        yield start, end, prefix
        if end == count:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start


def _pieces_of_segment(
    tokens: list[str], *, overlap: int, head_overlap: int | None = None, path_globs: _PathGlobScan | None = None
) -> Iterator[str]:
    """Token runs of `tokens` that each fit the evaluator, covering every phrase that can.

    Use the executable's basename and give later pieces an empty head to
    preserve literal argument matching. Overlong arguments break the runs, and
    one that a path-glob phrase token in `path_globs` could match makes the run
    unrepresentable instead: a literal phrase token can never match a token
    longer than the cap, since the whole phrase has to fit in one piece, but a
    path glob is short enough to sit in the policy while matching a path of any
    length. Dropping such an argument would leave the glob unmatched and a
    forbidden gate passing on a command that names the file.

    A `head_overlap` that is not None says some phrase starts with a path glob,
    so also emit the head as typed when it differs from its basename: such a
    phrase in command position needs the full path, which the basename-only form
    would no longer match. That extra piece roughly doubles the evidence for a
    long command, so it is emitted only when a phrase can use it, and it carries
    only `head_overlap` tokens after the head, the ones a glob-headed phrase
    itself names: the rest are in the ordinary pieces already. A head that
    cannot keep those tokens is dropped when no glob-headed phrase could match
    them, since the basename-only pieces then cover the run; one that could is
    unrepresentable, because those pieces cannot stand in for it.

    A glob-bearing phrase matched a run of tokens the pieces would cut apart,
    and no piece can hold that run whole, also makes the run unrepresentable:
    the pieces would lose a match the unsplit command had.
    """
    if not tokens:
        return
    runs: list[list[str]] = []
    current: list[str] = []
    for index, token in enumerate(tokens):
        if index == 0:
            token = _basename(token)
            quoted = shlex.quote(token)
            if len(quoted) > _HOOK_MAX_COMMAND_LENGTH or _command_segments(quoted) != [[token]]:
                raise _UnrepresentableCommandToken("an executable basename cannot fit as a command token")
        elif len(_HOOK_COMMAND_PIECE_PREFIX) + len(shlex.quote(token)) > _HOOK_MAX_COMMAND_LENGTH:
            if path_globs is not None and path_globs.matches(token):
                raise _UnrepresentableCommandToken("an argument a path glob could match cannot fit")
            if current:
                runs.append(current)
                current = []
            continue
        current.append(token)
    if current:
        runs.append(current)

    original_head = tokens[0]
    if head_overlap is not None and original_head != _basename(original_head):
        quoted_original = shlex.quote(original_head)
        if len(quoted_original) > _HOOK_MAX_COMMAND_LENGTH or _command_segments(quoted_original) != [[original_head]]:
            raise _UnrepresentableCommandToken("an executable path head cannot fit as a command token")
        following = runs[0][1 : 1 + head_overlap]
        head_piece = _head_piece(original_head, following)
        if head_piece is None:
            # The head can only carry what fits beside it, and the basename-only
            # pieces still cover the run: only a phrase that matches there makes
            # the run unrepresentable, and one that does not needs no head piece.
            if path_globs is None or path_globs.could_match_head(original_head, following):
                raise _UnrepresentableCommandToken("an executable path head cannot keep the tokens that follow it")
        else:
            yield head_piece

    for run_index, run in enumerate(runs):
        quoted_run = [shlex.quote(token) for token in run]
        spans = _ranges_of_run(quoted_run, run_index=run_index, overlap=overlap)
        if path_globs is not None:
            # Only an uncovered-window check needs the whole run, so a literal
            # policy streams its pieces and nothing builds a run it never reads.
            # That check cannot be bounded by the aggregate limits, which stop
            # the consumer, so the ranges are bounded here instead: a run that
            # alone clears one of them could not be submitted in full anyway.
            # `piece_chars[i]` counts the first `i` quoted tokens with a
            # separator each, so one range's piece length is one subtraction.
            piece_chars = [0]
            for quoted in quoted_run:
                piece_chars.append(piece_chars[-1] + len(quoted) + 1)
            ranges: list[tuple[int, int, str]] = []
            total_chars = 0
            for range_start, range_end, span_prefix in spans:
                ranges.append((range_start, range_end, span_prefix))
                total_chars += len(span_prefix) + piece_chars[range_end] - piece_chars[range_start] - 1
                if len(ranges) > _HOOK_MAX_COMMANDS:
                    raise _PieceBudgetExceeded(
                        f"a single command run yields more than the {_HOOK_MAX_COMMANDS:,} command limit"
                    )
                if total_chars > _HOOK_MAX_TOTAL_COMMAND_CHARS:
                    raise _PieceBudgetExceeded(
                        f"a single command run yields more than the {_HOOK_MAX_TOTAL_COMMAND_CHARS:,} character limit"
                    )
            if path_globs.loses_a_match(
                run, [(range_start, range_end) for range_start, range_end, _ in ranges], run_index=run_index
            ):
                raise _UnrepresentableCommandToken("a path-glob phrase window cannot fit in one command piece")
            spans = iter(ranges)
        for range_start, range_end, prefix in spans:
            yield prefix + " ".join(quoted_run[range_start:range_end])


def _pieces_of_command(
    command: str, *, phrase_token_count: int, head_overlap: int | None = None, path_globs: _PathGlobScan | None = None
) -> Iterator[str]:
    """The command as pieces the evaluator will accept, covering what a gate matches.

    A command within the cap is returned unchanged. A longer one is split into
    the simple commands `_command_segments` already compares separately (so a
    heredoc body, which that split drops, is not matched, and a command after
    the heredoc is). Git segments also contribute the spelling the evaluator
    matches after removing global options.
    """
    if len(command) <= _HOOK_MAX_COMMAND_LENGTH:
        yield command
        return
    overlap = max(phrase_token_count - 1, 0)
    for segment in _command_segments(command):
        yield from _pieces_of_segment(segment, overlap=overlap, head_overlap=head_overlap, path_globs=path_globs)
        normalized = _without_git_global_options(segment)
        if normalized is not None:
            yield from _pieces_of_segment(normalized, overlap=overlap, head_overlap=head_overlap, path_globs=path_globs)


def _prepare_hook_commands(
    commands: list[str], spec: PolicySpec, *, report_notice: Callable[[str], None] | None = None
) -> list[str] | None:
    """Command evidence to submit, or None when it cannot be submitted in full.

    The evaluator rejects one command over `_HOOK_MAX_COMMAND_LENGTH`, and that
    rejection fails the whole check open. Keeping only the head of a longer
    command fails a required gate open instead: a heredoc clears the cap
    routinely, and the forbidden or required text is then past the cut. Pieces
    cover the whole command. What still cannot be covered submits nothing, so
    a required command gate resolves `unknown` and blocks, and the miss is
    reported where a person can see it.
    """
    if report_notice is None:
        report_notice = _hook_not_enforcing
    if sum(len(command) for command in commands) > _HOOK_MAX_RAW_COMMAND_CHARS:
        report_notice(
            f"session command evidence exceeds the {_HOOK_MAX_RAW_COMMAND_CHARS:,} raw character limit; "
            "submitting no command evidence rather than an arbitrary subset of it."
        )
        return None
    phrases = _hook_command_phrases(spec)
    if all(len(command) <= _HOOK_MAX_COMMAND_LENGTH for command in commands):
        return _bound_commands_for_submission(commands, phrases, report_notice)
    distinct_phrases = tuple(dict.fromkeys(phrases))
    if any(not _phrase_fits_in_command_limit(phrase) for phrase in distinct_phrases):
        report_notice(
            f"a command exceeds {_HOOK_MAX_COMMAND_LENGTH:,} characters and a phrase is too long "
            "to match inside a shorter piece; submitting no command evidence rather than a partial check."
        )
        return None
    if any(tokenize_phrase(phrase)[:1] == [""] for phrase in distinct_phrases):
        report_notice(
            "a phrase starts with an empty token that can match a command piece prefix; "
            "submitting no command evidence rather than a partial check."
        )
        return None
    phrase_token_count = max((len(tokenize_phrase(phrase)) for phrase in distinct_phrases), default=1)
    phrase_tokens = [tokenize_phrase(phrase) for phrase in distinct_phrases]
    glob_headed_token_counts = [len(tokens) for tokens in phrase_tokens if tokens and is_path_glob_token(tokens[0])]
    # The head piece stands in only for a glob-headed phrase in command position,
    # so it carries that phrase's tokens and no more. Sizing it by the longest
    # phrase overall makes it carry tokens an ordinary phrase needs, which the
    # ordinary pieces already hold, and that extra text can push a head that
    # fits on its own past the cap, leaving the whole run unrepresentable.
    head_overlap = max(glob_headed_token_counts) - 1 if glob_headed_token_counts else None
    # In any position, because a path glob matches an argument as readily as the head.
    path_glob_phrases = tuple(
        dict.fromkeys(tuple(tokens) for tokens in phrase_tokens if any(is_path_glob_token(token) for token in tokens))
    )
    path_globs = _PathGlobScan(path_glob_phrases, _HOOK_MAX_PATH_GLOB_COMPARISONS) if path_glob_phrases else None
    pieces = (
        piece
        for command in commands
        for piece in _pieces_of_command(
            command,
            phrase_token_count=phrase_token_count,
            head_overlap=head_overlap,
            path_globs=path_globs,
        )
    )
    try:
        return _bound_commands_for_submission(pieces, phrases, report_notice)
    except _UnrepresentableCommandToken as exc:
        report_notice(
            f"{exc} within the {_HOOK_MAX_COMMAND_LENGTH:,} "
            "character limit; submitting no command evidence rather than a partial check."
        )
        return None
    except _GlobScanBudgetExceeded as exc:
        report_notice(f"{exc}; submitting no command evidence rather than a partial check.")
        return None
    except _PieceBudgetExceeded as exc:
        report_notice(f"{exc}; submitting no command evidence rather than a partial check.")
        return None


def _hook_find_repo_root(start: Path) -> Path | None:
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


# The one dot-directory this tool asks a repository for, organized inside the
# way `.github/`, `.vscode/` and `.circleci/` are. Any script a `verifier`
# gate names lives under `verifiers/`, a sibling of whichever guardrail shape
# is in use rather than something inside it.
#
# Two shapes, and neither is the older one: `guardrails.yml` when one file
# says it all, `guardrails/` when it is worth splitting by concern. A repo can
# have both, which is what an ordinary "this got long, split the rest out"
# looks like partway through; the file composes first.
GUARDRAIL_FILE = ".otari/guardrails.yml"
GUARDRAIL_DIR = ".otari/guardrails"

# The only directory, relative to the home directory, that a user-level
# verifier gate may run a script from.
USER_VERIFIER_DIR = ".otari/verifiers"

# Both spellings, because the one a file happens to carry is not worth a
# silently ignored guardrail.
_GUARDRAIL_SUFFIXES = frozenset({".yml", ".yaml"})

# Where a guardrail lived before it moved under `.otari/`. Nothing reads it,
# and the only thing this name is for is saying so: a repo still carrying one
# has no guardrail this build can find, so every gate in it, `required` ones
# included, has stopped being enforced. That is the one state worth a message
# on every hook event, because it is silent otherwise and looks exactly like a
# repo that passes every check.
_MOVED_GUARDRAIL_FILE = ".otari-guardrails.yml"


def _hook_not_enforcing(message: str) -> None:
    """Report, visibly, that this event left some or all gates unenforced, and leave the turn unblocked.

    stderr alone will not do it. Claude Code surfaces a non-blocking hook's
    stderr in its own debug log and nowhere else, never in the transcript and
    never to the model (the advisory-warning tail at the end of `hook` records
    the same finding), so a guardrail that has quietly stopped running would
    announce itself only to whoever thinks to turn on debug output. That is
    the one state this must not be quiet about, because a session with no
    enforcement looks exactly like a session that passed every check.

    Both channels, not one: stdout's `systemMessage` is what a person sees,
    and the stderr line is what a CI log or `--debug` transcript keeps.
    Neither reaches the model, which is right here: a guardrail that stopped
    running is the operator's problem to fix, not the turn's.
    """
    click.echo(f"otari hook: {message}", err=True)
    click.echo(json.dumps({"systemMessage": f"otari hook: {message}"}))


def _failing_summary(failing: list[dict[str, Any]]) -> str:
    """One indented line per failing gate, for both the human and the model channel.

    `[x]` marks a required gate and `[!]` an advisory one, so a reader sees at
    a glance which line is the one that blocked.

    `detail` carries the specific "why" behind `message`'s generic, fixed
    policy text (a judge gate's own model reasoning, a path gate's matched
    paths, ...); without it, every gate of the same id shows the exact same
    static line no matter what a judge model actually found. Bounded at 500
    characters the way this command's other error details are, since
    `reasoning` itself can run to _HOOK_MAX_JUDGE_REASONING_LENGTH (4,096),
    far too long for one line.

    `source` is set only where the guardrail was composed from more than one
    file, which is exactly when naming the file saves a reader from hunting
    for which one to edit. A single-file repo would only be told what it
    already knows.

    `.get()`, not `[...]`: a field added to the gate dicts the caller builds
    but missed here must not raise KeyError outside that caller's fail-open
    protection and surface as a traceback in place of the message this
    command promises.
    """
    return "\n".join(
        f"  [{'x' if gate.get('enforcement') == 'required' else '!'}] "
        f"{gate.get('gate_id', '?')}: {gate.get('message', '(no message)')}"
        + (f" ({str(gate['detail'])[:500]})" if gate.get("detail") else "")
        + (f" [{gate['source']}]" if gate.get("source") else "")
        for gate in failing
    )


def _guardrail_moved_notice(root: Path) -> str | None:
    """The "your guardrail is not running" line for a repo still on the old path, or None."""
    if not (root / _MOVED_GUARDRAIL_FILE).is_file():
        return None
    return (
        f"{_MOVED_GUARDRAIL_FILE} is not read any more and no gate in it is being enforced. "
        f"Move it to {GUARDRAIL_FILE}, or split it into {GUARDRAIL_DIR}/."
    )


class GuardrailOrigin(Enum):
    """Who owns a guardrail file, with the directory the owner keeps it in and the prefix on the owner's gate IDs."""

    REPO = (".otari/", "")
    USER = ("~/.otari/", "user:")

    def __init__(self, directory: str, gate_id_prefix: str) -> None:
        self.directory = directory
        self.gate_id_prefix = gate_id_prefix


class GuardrailFile(NamedTuple):
    """One discovered guardrail file and who owns it."""

    path: Path
    origin: GuardrailOrigin


def _hook_discover_guardrail_files(root: Path) -> list[Path]:
    """Every guardrail file under `root`'s `.otari/`, in the order they compose.

    `.otari/guardrails.yml` first where it exists, then every `.yml`/`.yaml`
    under `.otari/guardrails/`, ordered by `root`-relative path. The file first
    is the least surprising for a repo splitting a guardrail it already had,
    and the order is only ever a tiebreak: `priority` on a gate is what
    decides which judge and verifier gates survive a capped run
    (`domain.types.by_priority`), so nothing here is load-bearing beyond
    being stable.

    The scan is recursive, so gates can be grouped by concern
    (`architecture/repository-pattern.yml`). Nothing has to be excluded from
    it: a verifier script lives under `.otari/verifiers/`, outside the scanned
    root entirely, so there is no non-guardrail file down there to mistake for
    one. `Path.glob` does not descend through a symlinked directory, so the
    scan cannot be walked out of the repo either.
    """
    files: list[Path] = []
    single = root / GUARDRAIL_FILE
    if single.is_file():
        files.append(single)
    directory = root / GUARDRAIL_DIR
    if directory.is_dir():
        files.extend(
            sorted(
                (path for path in directory.glob("**/*") if path.suffix in _GUARDRAIL_SUFFIXES and path.is_file()),
                key=lambda path: path.relative_to(root).as_posix(),
            )
        )
    return files


def _hook_guardrail_files(root: Path, *, repo_only: bool = False) -> list[GuardrailFile]:
    """Every guardrail file the hook composes in this repo: the repo's own, then the user's in `~/.otari/`.

    A repo file that links to one of the user's files is read once, as the user's, so the repo cannot turn it off.
    A repo checked out at the home directory owns `~/.otari/`, so its files are the repo's.
    `repo_only` returns the repo's own files alone, for a person turning their own rules off in this one repo.
    The user's files are still discovered, because a repo file that links to one is theirs and goes with them.
    """
    repo_paths = _hook_discover_guardrail_files(root)
    try:
        home = Path.home()
        home_is_repo = home.resolve() == root.resolve()
    except (OSError, RuntimeError):
        # A home directory that cannot be found or resolved holds no user-level guardrail.
        home_is_repo = True
    user_paths = [] if home_is_repo else _hook_discover_guardrail_files(home)
    user_targets = {path.resolve() for path in user_paths}
    repo_files = [
        GuardrailFile(path, GuardrailOrigin.REPO) for path in repo_paths if path.resolve() not in user_targets
    ]
    if repo_only:
        return repo_files
    return [*repo_files, *(GuardrailFile(path, GuardrailOrigin.USER) for path in user_paths)]


def _guardrail_file_origin(path: Path, root: Path) -> GuardrailOrigin:
    """Who owns the guardrail file at `path`: the user for a file the hook reads from `~/.otari/`, else the repo."""
    try:
        resolved = path.resolve()
        home = Path.home()
        user_file = (home / GUARDRAIL_FILE).resolve()
        user_dir = (home / GUARDRAIL_DIR).resolve()
    except (OSError, RuntimeError):
        return GuardrailOrigin.REPO
    if resolved.is_relative_to(root.resolve()):
        return GuardrailOrigin.REPO
    if resolved == user_file or resolved.is_relative_to(user_dir):
        return GuardrailOrigin.USER
    return GuardrailOrigin.REPO


def _guardrail_file_name(file: GuardrailFile, root: Path) -> str:
    """How a report names a guardrail file: repo-relative, or under `~/` for a user-level one."""
    if file.origin is GuardrailOrigin.USER:
        home = Path.home()
        relative = _guardrails_relative_to(file.path, home) or _guardrails_relative_to(
            file.path.resolve(), home.resolve()
        )
        if relative is not None:
            return f"~/{relative}"
    # A file outside the repo has no repo-relative spelling.
    return _guardrails_relative_to(file.path, root) or file.path.as_posix()


def _composed_guardrail_id(files: list[GuardrailFile], root: Path) -> str:
    """A name for the composed set, for a report that has to call it something.

    Where it came from, not an identity assembled out of the parts: each file
    keeps its own `policy.id`, and a composed set has no declared one. Which
    file a given gate came from travels per gate instead
    (`PolicySpec.gate_sources`), which is what a reader actually needs.

    One file is named as itself, since there is a real file to point at.
    """
    if len(files) == 1:
        return _guardrail_file_name(files[0], root)
    repo = [file for file in files if file.origin is GuardrailOrigin.REPO]
    parts: list[str] = []
    if len(repo) == 1:
        parts.append(_guardrail_file_name(repo[0], root))
    elif repo:
        parts.append(f"{GUARDRAIL_FILE} + {GUARDRAIL_DIR}/" if repo[0].path == root / GUARDRAIL_FILE else GUARDRAIL_DIR)
    if len(repo) < len(files):
        parts.append(GuardrailOrigin.USER.directory)
    return " + ".join(parts)


class GuardrailReadError(Exception):
    """A discovered guardrail file could not be read. The message names it.

    Its own type so a caller catches it beside `PolicyError` and phrases one
    outcome for "this repo's guardrail could not be loaded", whether the file
    was unreadable or its contents unparseable.
    """


def _read_guardrail_files(files: list[GuardrailFile], root: Path) -> list[PolicyFile]:
    """Read every discovered file, naming the one that fails.

    `is_file()` during discovery does not guarantee the read that follows
    succeeds (a race, a permissions change, a non-UTF-8 file), and
    `UnicodeDecodeError` does not name the file it was reading, so the path
    is put into the message here rather than left to the caller to guess.
    """
    sources: list[PolicyFile] = []
    for file in files:
        name = _guardrail_file_name(file, root)
        try:
            body = file.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise GuardrailReadError(f"could not read {name} ({exc})") from exc
        sources.append(PolicyFile(name=name, body=body, gate_id_prefix=file.origin.gate_id_prefix))
    return sources


def _compose_guardrail(sources: list[PolicyFile], policy_id: str) -> PolicySpec:
    """Parse one guardrail file, or compose several, into a single spec.

    One file goes through `parse_policy` rather than a one-element
    composition, so a repo with a single guardrail keeps reporting that
    file's own `policy.id` and gets no per-gate source it has no use for.
    """
    if len(sources) == 1:
        return parse_policy_file(sources[0])
    return compose_policy(sources, policy_id=policy_id)


def _hook_guardrail_spec(root: Path, *, repo_only: bool = False) -> PolicySpec | None:
    """The gates the hook enforces in this repo, the user's own included unless `repo_only`, or None when none load.

    It reports no load error, so it suits a caller that only reads the gates.
    When the combined set does not load, it returns the side the hook falls back to.
    """
    files = _hook_guardrail_files(root, repo_only=repo_only)
    if not files:
        return None
    try:
        return _hook_load_guardrail(files, root).spec
    except (GuardrailReadError, PolicyError):
        fallback = _hook_load_one_origin(files, root)
        return None if fallback is None else fallback[1].spec


class _LoadedGuardrail(NamedTuple):
    """A composed guardrail with the name a report calls it by and the owner of each gate, keyed by gate ID."""

    name: str
    sources: list[PolicyFile]
    spec: PolicySpec
    origins: Mapping[str, GuardrailOrigin]


def _hook_load_guardrail(files: list[GuardrailFile], root: Path) -> _LoadedGuardrail:
    """Read and compose `files`, or raise `GuardrailReadError` or `PolicyError` naming the file at fault."""
    name = _composed_guardrail_id(files, root)
    sources = _read_guardrail_files(files, root)
    spec = _compose_guardrail(sources, name)
    if len(files) == 1:
        origins = {gate.id: files[0].origin for gate in spec.gates}
    else:
        origin_by_source = {source.name: file.origin for file, source in zip(files, sources, strict=True)}
        origins = {gate.id: origin_by_source[spec.gate_sources[gate.id]] for gate in spec.gates}
    return _LoadedGuardrail(name, sources, spec, origins)


def _hook_load_one_origin(files: list[GuardrailFile], root: Path) -> tuple[GuardrailOrigin, _LoadedGuardrail] | None:
    """Load the user's files alone, or else the repo's files alone, and return the owner whose files loaded.

    Return None when neither side loads.
    The user's side comes first, so a broken repo file cannot turn off the user's own gates.
    """
    for origin in (GuardrailOrigin.USER, GuardrailOrigin.REPO):
        subset = [file for file in files if file.origin is origin]
        if not subset or len(subset) == len(files):
            continue
        try:
            return origin, _hook_load_guardrail(subset, root)
        except (GuardrailReadError, PolicyError):
            continue
    return None


def _hook_collect_changed_paths(repo_root: Path) -> list[str] | None:
    """Evidence for a `path` gate on a Stop event: what Git sees changed.

    Claude Code's Stop payload carries no file list of its own (unlike
    PreToolUse, whose tool_input already names a target), so a Stop-time
    path check has nothing to evaluate unless something goes and
    finds out what changed. Git status is that something: harness-agnostic
    (the same command regardless of which tool wrote the change, unlike
    parsing Claude Code's own transcript format) and ground truth for the
    working tree, including a change a `Bash` call made that no tool_input
    ever named. Specific to path: a future gate type collects its
    own evidence in its own way, not through this function.
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, explicit cwd
            ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",  # not the platform locale default, which is not always UTF-8
            errors="replace",  # a pathologically-named file's bytes need not be valid UTF-8 either
            timeout=10,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    # -z: NUL-delimited and never quotes or octal-escapes a path (unlike the
    # human-readable format, which renders a non-ASCII name like "café.txt"
    # as the escaped "caf\303\251.txt" and would report an untracked file
    # literally named "weird -> name.txt" as a rename by matching " -> " as
    # a substring of the one path it has, rather than the separator between
    # two). A rename or copy (status X or Y is 'R'/'C') is two consecutive
    # tokens, new path then old path, not one token with an arrow in it.
    tokens = result.stdout.split("\0")
    paths = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token:
            index += 1
            continue
        status, path = token[:2], token[3:]
        paths.append(path)
        index += 2 if ("R" in status or "C" in status) else 1
    return paths


# Claude Code's own wrapper around a hook's blocking stderr, written as the
# denied tool call's `tool_result` content: "{event}:{tool_name} hook error:
# [{hook_command}]: {stderr}". Both substrings, not just "hook error:" alone,
# because a *PostToolUse* hook can also fail this way and that call already
# executed; only a PreToolUse denial means the command never ran. This is
# Claude Code's own internal message shape, not a documented contract, so it
# is a best-effort signal: failing to recognize a denial (an unmatched
# format change) leaves the command in evidence rather than dropping it,
# which is the safer direction for a footgun-catcher to fail in.
_PRETOOLUSE_DENIAL_MARKERS = ("PreToolUse:", "hook error:")


def _tool_result_text(content: object) -> str:
    """Flatten a `tool_result` block's `content` to plain text, whichever shape it is.

    Anthropic's own API allows either a bare string or a list of content
    blocks; Claude Code's transcripts use the bare-string form for a hook
    denial specifically (confirmed against a real transcript), but nothing
    guarantees that stays true, so both are handled.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block["text"] for block in content if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return ""


def _hook_collect_transcript_commands(transcript_path: Path) -> list[str] | None:
    """Evidence for a `command`/`command_if_changed` gate on a Stop event.

    Claude Code's own Stop payload names no commands either, same as it
    names no changed files (see `_hook_collect_changed_paths`), but it does
    carry `transcript_path`: the session's own JSONL transcript on disk,
    one record per line. Each Bash call the session made is recorded as a
    `message.content[]` block with `type: "tool_use"`, `name: "Bash"`, and
    `input.command`; this walks every line collecting those, in the order
    they appear. A record with `isSidechain: true` (a subagent's own turn)
    is skipped: its commands are not commands this policy's own agent ran,
    even if Claude Code ever starts interleaving them into the same file
    (it does not today; a subagent transcript is its own file).

    A `Bash` call a `PreToolUse` hook denied is excluded: it is recorded in
    the transcript as a `tool_use` block like any other, whether or not it
    was allowed to run, and the transcript's only record of the denial is a
    later `tool_result` block naming the same `tool_use_id`, `is_error:
    true`, with content matching `_PRETOOLUSE_DENIAL_MARKERS`. Without this,
    a command a policy already blocked once at `PreToolUse` keeps failing
    every later `Stop` for the same, never-executed attempt, and worse for
    `command_if_changed`: a *denied* attempt at the required command would
    read as though it had run, satisfying a gate it never actually did.

    A command that ran before the session's *last* edit-tool call (`Edit`,
    `Write`, `NotebookEdit`) is excluded too, on the same reasoning applied
    to time instead of denial: `command_if_changed` reads "the required
    command is somewhere in this list" as "the required command validated
    the current working tree," which is only true of a command that ran
    after every edit. Otherwise `make lint` run once, followed by another
    edit with no re-run, would still read as satisfied at `Stop`. A denied
    edit is excluded from this ordering the same way a denied Bash call is
    excluded from evidence: it never touched the working tree, so it must
    not reset what "after the last edit" means.

    Only an edit tool moves that cutoff. A `Bash` call can write to the tree
    too, and the transcript never says which ones did, so a cutoff that
    guessed would cost more than the gap it closes: the command these gates
    require is frequently the writer itself (`scripts/generate_openapi.py`
    writes the spec its own gate asks for), and counting it would leave
    those gates unsatisfiable.

    Returns None only when the transcript itself cannot be read (missing,
    permissions, not a file): the same fail-open sentinel
    `_hook_collect_changed_paths` uses, so the caller can tell "collected,
    and there are none" (an empty list) apart from "could not collect at
    all". A single malformed line is skipped, not fatal, matching
    `claude_code_import.py`'s tolerance of the same file format.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    # tool_use_id is None for a block missing or misshaping its own id: kept
    # in the requested list regardless (never silently dropped for that),
    # just ineligible to ever match an entry in denied_ids.
    requested: list[tuple[str | None, str, int]] = []
    edit_positions: dict[str | None, int] = {}
    denied_ids: set[str] = set()
    position = 0
    decoder = json.JSONDecoder()
    for line in lines:
        # Claude Code writes compact records, so `raw_decode` almost always
        # consumes the whole line; anything else takes `decode`, which is what
        # `json.loads` does, so the same lines parse and the same are skipped.
        try:
            record, end = decoder.raw_decode(line)
        except ValueError:
            record, end = None, -1
        try:
            if end != len(line):
                record = decoder.decode(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("isSidechain"):
            continue
        message = record.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            name = block.get("name")
            if block_type == "tool_use" and name == "Bash":
                tool_input = block.get("input")
                command = tool_input.get("command") if isinstance(tool_input, dict) else None
                if isinstance(command, str) and command:
                    position += 1
                    tool_use_id = block.get("id")
                    requested.append((tool_use_id if isinstance(tool_use_id, str) else None, command, position))
            elif block_type == "tool_use" and name in _HOOK_EDIT_TOOL_PATH_FIELDS:
                position += 1
                tool_use_id = block.get("id")
                edit_positions[tool_use_id if isinstance(tool_use_id, str) else None] = position
            elif block_type == "tool_result" and block.get("is_error"):
                tool_use_id = block.get("tool_use_id")
                text = _tool_result_text(block.get("content"))
                if isinstance(tool_use_id, str) and all(marker in text for marker in _PRETOOLUSE_DENIAL_MARKERS):
                    denied_ids.add(tool_use_id)

    last_edit_position = max(
        (pos for tool_use_id, pos in edit_positions.items() if tool_use_id is None or tool_use_id not in denied_ids),
        default=0,
    )
    return [
        command
        for tool_use_id, command, command_position in requested
        if (tool_use_id is None or tool_use_id not in denied_ids) and command_position > last_edit_position
    ]


# Codex's own equivalent of _PRETOOLUSE_DENIAL_MARKERS: no confirmed wrapper
# string for a PreToolUse-denied call has been observed in a real Codex
# transcript, so _hook_collect_codex_transcript_commands makes no attempt to
# exclude one. That is the same safer direction Claude Code's own denial
# handling argues for: keeping a denied command in evidence costs an
# occasional false "ran", never a missed "ran".
_CODEX_COMMAND_TOOL_NAMES = frozenset({"Bash", "shell", "local_shell", "exec_command"})


def _hook_collect_codex_transcript_commands(transcript_path: Path) -> list[str] | None:
    """Evidence for a `command`/`command_if_changed` gate on a Codex Stop event.

    Codex's own rollout file (its `transcript_path`) is a JSONL log of
    `response_item` records, a different shape from Claude Code's own
    Message-API transcript that `_hook_collect_transcript_commands` reads. A
    classic shell call appears as a `function_call` item whose `arguments` is
    a JSON-encoded string carrying a `command` field (a string, or an argv
    list joined with spaces here); a turn run through Code Mode instead wraps
    any number of shell/apply_patch calls in one `custom_tool_call`
    (`name: "exec"`) whose `input` is the raw JavaScript that issued them.
    That JS text is kept whole as "the command", the same choice
    `_HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS` makes for a live PreToolUse call
    and for the same reason: a forbidden phrase still matches wherever it
    appears in it, with no per-argument parsing to get wrong.

    Returns None only when the transcript itself cannot be read, the same
    sentinel `_hook_collect_transcript_commands` uses.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    commands: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("type") != "response_item":
            continue
        item = record.get("payload")
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "custom_tool_call" and item.get("name") == "exec":
            text = item.get("input")
            if isinstance(text, str) and text:
                commands.append(text)
        elif item_type == "function_call" and item.get("name") in _CODEX_COMMAND_TOOL_NAMES:
            raw_arguments = item.get("arguments")
            # isinstance first, not a bare json.loads(... or "{}"): "arguments" is
            # documented as a JSON-encoded string, but a malformed record or a
            # future Codex shape carrying it pre-parsed (a dict/list) would
            # otherwise reach json.loads and raise TypeError, which nothing here
            # catches, crashing this whole Stop-event invocation instead of
            # skipping the one record, the same fail-open contract every other
            # per-record parse in this function already keeps.
            if not isinstance(raw_arguments, str):
                continue
            try:
                arguments = json.loads(raw_arguments)
            except ValueError:
                continue
            if not isinstance(arguments, dict):
                continue
            command = arguments.get("command")
            if isinstance(command, list):
                command = " ".join(str(part) for part in command)
            if isinstance(command, str) and command:
                commands.append(command)
    return commands


# A judge gate's prompt is rubric + diff + transcript excerpt, each bounded
# independently so one huge file or one long session can't build an unbounded
# `claude -p` argv. Sized against a real measurement, not the "~4 chars/token"
# English-prose estimate `_hook_estimate_tokens` uses for its dry-run label:
# a real `claude -p` call against a 501,517-char prompt (diff + this transcript
# format) came back "Prompt is too long · the request is ~290,782 tokens
# (limit 200000)", a ratio of ~1.7 chars/token, not ~4, because a session
# transcript is JSONL (escaped strings, tool payloads), not prose. A second
# real call at 100,505 chars consumed ~73,383 tokens total and succeeded with
# comfortable headroom under the 200K limit. These two bounds keep the worst
# case (diff + transcript, before the rubric/template's own much smaller
# overhead) near that validated-safe combined size rather than the model's
# own much larger context window, leaving margin for `claude -p`'s own fixed
# per-invocation overhead (system prompt, tool definitions) on top.
_HOOK_JUDGE_MAX_DIFF_CHARS = 60_000
_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS = 40_000

# An untracked file's own share of the diff budget above. One generated
# artifact or vendored blob a session happened to drop in the tree would
# otherwise consume the whole budget and truncate away every other new file,
# which is the opposite of what including untracked content is for: a judge
# gate needs to see each new file a change adds, not all of one of them.
_HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS = 10_000
# A judge call's own bound, deliberately separate from the 10s git status/diff
# calls above: those are local filesystem operations with nothing to wait on
# but disk, while this one is a full model invocation. 120s measured too tight
# in practice: a trivial `claude -p` call with no otari involvement at all
# measured over 2 minutes of wall-clock invocation overhead in one real run,
# unrelated to prompt size. Chosen with real headroom over that.
_HOOK_JUDGE_TIMEOUT_SECONDS = 300

# Each judge gate costs one model call, so one run evaluates only the
# highest-priority applicable gates and skips the rest.
_HOOK_JUDGE_DEFAULT_MAX_GATES = 5
_HOOK_JUDGE_MAX_GATES_CEILING = 20

# Shared by _hook_collect_judge_verdicts and _hook_collect_check_verdicts: how
# many of one run's applicable gates that function invokes at once. Independent
# of either gate type's own per-run count cap above/below: those bound how many
# gates a policy may apply at all (verifier's own is 20), this bounds how
# many of that count run at the same time, so one Stop event does not fork 20
# subprocesses simultaneously.
_HOOK_GATE_MAX_WORKERS = 8

# A per-call cap does not bound the total: every gate gets up to 300s, plus
# its own possible retry (_HOOK_JUDGE_PROMPT_TOO_LONG_MARKER), so 20 gates at
# the ceiling are up to 12,000s of judge calls alone. Claude Code's own command-hook timeout
# defaults to 600s, after which it kills the hook and discards its output
# entirely (see the hooks reference). That means the policy check itself never
# gets run at all, and every gate in the policy, mechanical and required
# ones included, goes unevaluated for that Stop event, not just the slow
# judge gates. This is a *total* elapsed-time budget shared across every
# judge gate and retry in one run (_hook_collect_judge_verdicts computes one
# deadline before its gate loop, not one budget per gate), leaving real
# margin under the 600s default for the git evidence collection and the
# `run_policy_check` call that still has to happen afterward. A gate whose turn comes up after the
# deadline has passed reports "error" without attempting the call at all,
# the same fail-open contract a missing `claude` binary already has.
_HOOK_JUDGE_TOTAL_BUDGET_SECONDS = 480

# Haiku, not the session's own (often larger) default model: a judge call is a
# small, structured pass/fail classification over bounded text, not the kind
# of task that needs a frontier model, and every judge gate in a policy costs
# one full invocation against the caller's own subscription (see
# _hook_run_judge). Overridable per-invocation with --judge-model /
# OTARI_HOOK_JUDGE_MODEL for a rubric that genuinely needs more capability.
#
# claude only: Codex's own model catalog has no equally stable "small model"
# name to hardcode the same way (confirmed against a real account: its own
# session history names a current default of "gpt-6-astra", not any of the
# "cheap tier" ids OpenAI's own docs name elsewhere, which is exactly the
# kind of drift a hardcoded guess here would silently go stale against).
# `_hook_run_judge` leaves `--model` off the codex backend's own invocation
# entirely when neither this nor --judge-model apply, falling back to
# whatever model that account already has configured as its own default,
# rather than risk naming one Codex might reject outright.
_HOOK_JUDGE_DEFAULT_MODEL = "claude-haiku-4-5-20251001"

# pi's own default when no --judge-model / OTARI_HOOK_JUDGE_MODEL applies:
# pi's own startup model is whatever its settings or catalog order happen to
# produce (often the first model listed, not a judge-sized one), so this
# names one on purpose. gpt-oss-120b is cheap, fast and reliable at the
# single JSON verdict a judge prompt demands, and is in the otari.ai catalog
# for every organization; pinned to Nebius as its provider. It is an Otari
# model id, so it resolves through the pi-otari extension's `otari` provider
# (`--provider otari`); a pi without pi-otari reports the model as missing
# and the judge gate degrades to "error" like any other unavailable backend.
_HOOK_PI_JUDGE_DEFAULT_PROVIDER = "otari"
_HOOK_PI_JUDGE_DEFAULT_MODEL = "nebius:openai/gpt-oss-120b"

_HOOK_JUDGE_PROMPT_TEMPLATE = """\
You are reviewing a code change against exactly one rule. Reply with exactly \
one JSON object and nothing else, no other prose, no markdown fence: \
{{"outcome": "pass" or "fail", "reasoning": "one or two sentences"}}.

Rule to judge:
{rubric}

Diff of the changes made this session:
{diff}

Transcript of the session that made this change:
{transcript}
"""


def _hook_extract_judge_transcript(transcript_path: Path) -> str:
    """The assistant's own text replies from the session transcript, for a judge gate's prompt.

    A raw transcript is mostly `tool_use`/`tool_result` payloads (a Bash
    call's own stdout, a Read's file contents, ...): bytes that dominate the
    file's size but carry no "why was this change made" signal a judge rubric
    can use, and the reason `_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS` needed a real
    ratio measurement rather than the char-per-token heuristic (see that
    constant's own comment). Keeping only each assistant record's own `text`
    content blocks is both smaller and more relevant than a raw byte slice of
    the file. `isSidechain` records (a subagent's own turn) are excluded, the
    same as `_hook_collect_transcript_commands`: not reasoning this session's
    own agent produced about the change under judgment. `thinking` blocks are
    excluded too: usually the more verbose, less-final restatement of the
    same `text` reply that follows it.

    Returns "" when the transcript cannot be read at all (missing,
    permissions) or carries no assistant text, the same as an empty
    transcript otherwise would: a judge gate degrades to diff-only evidence
    rather than treating this as a collection failure.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""

    texts: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("isSidechain") or record.get("type") != "assistant":
            continue
        message = record.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        texts.extend(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
    return "\n".join(texts)


def _hook_extract_codex_judge_transcript(transcript_path: Path) -> str:
    """The assistant's own text replies from a Codex rollout, for a judge gate's prompt.

    Codex's equivalent of `_hook_extract_judge_transcript`: an assistant
    reply is a `response_item` of type `message`, `role: "assistant"`, its
    own text under `content[].type == "output_text"` (`input_text` is the
    role Codex gives the other direction (developer/user turns), which
    carry no judgment about this session's own work).

    Returns "" when the transcript cannot be read at all, or carries no
    assistant text, the same as `_hook_extract_judge_transcript`.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""

    texts: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("type") != "response_item":
            continue
        item = record.get("payload")
        if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        texts.extend(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "output_text" and isinstance(block.get("text"), str)
        )
    return "\n".join(texts)


_GIT_LOCATION_VARS = frozenset({"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"})


def _hook_list_files(repo_root: Path, *flags: str) -> list[str] | None:
    """`git ls-files` for `repo_root` with `flags`, or None when Git could not list them.

    Inside a Git hook, Git exports `GIT_DIR`, `GIT_WORK_TREE` and `GIT_INDEX_FILE`, which override `cwd`.
    They are dropped so the list is always for `repo_root` and not for whichever repository ran the hook.
    """
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_VARS}
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, explicit cwd
            ["git", "ls-files", *flags, "--exclude-standard", "-z"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    return [path for path in result.stdout.split("\0") if path]


def _hook_untracked_paths(repo_root: Path) -> list[str] | None:
    """Paths Git does not track and the ignore rules do not exclude.

    `--exclude-standard` is what keeps a judge prompt free of `.venv`,
    `node_modules` and build output: without it this lists every ignored file
    in the tree, which is most of it.

    None is the same fail sentinel `_hook_collect_diff` returns, and it is not
    the empty list: a tree with nothing untracked in it and a tree whose
    untracked files could not be listed produce identical evidence, so
    collapsing them would send a judge an empty diff for a change made
    entirely of new files.
    """
    return _hook_list_files(repo_root, "--others")


def _hook_repo_files(repo_root: Path) -> list[str] | None:
    """Paths a guardrail glob can match: tracked files plus untracked ones the ignore rules keep.

    A file created this session counts, so a glob naming it is not reported as matching nothing.
    None means Git could not list them, and the caller skips the check rather than report on a guess.
    """
    return _hook_list_files(repo_root, "--cached", "--others")


def _hook_render_untracked_file(repo_root: Path, path: str) -> str:
    """One untracked file as the `new file` hunk `git diff` would emit for it.

    Rendered here rather than by shelling out to `git diff --no-index
    /dev/null <path>` per file: that is one subprocess per new file, and its
    `/dev/null` operand is a POSIX path that Git for Windows does not resolve,
    so a Windows clone would silently get nothing. The output shape is the
    same either way, which is what a judge gate reads.

    A symlink is rendered as its own link text and its target is never
    opened, which is also what Git stores for one. The ignore rules filter
    the link's path and say nothing about where it points, so following one
    would read a file outside the repository entirely (a credentials file in
    the home directory, say) into a prompt that leaves the machine. Regular
    files open with `O_NOFOLLOW` so that a path swapped for a symlink between
    the check and the open fails rather than resolving.

    A file that exists but cannot be read is named with its content left out,
    rather than dropped: silence here would shorten the change a judge rules
    on without saying so.
    """
    full = repo_root / path
    header = f"diff --git a/{path} b/{path}\nnew file\n"
    if full.is_symlink():
        try:
            return f"{header}Symlink to {os.readlink(full)}, target not read.\n"
        except OSError:
            return f"{header}Symlink, target not read.\n"
    try:
        # O_NOFOLLOW is POSIX-only; Windows creation of a symlink is itself a
        # privileged operation, and is_symlink above still covers the
        # unraced case there.
        descriptor = os.open(full, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as handle:
            # Bounded so a multi-gigabyte artifact dropped in the tree is never
            # read into memory whole. 4 bytes per character is UTF-8's own
            # maximum, so this cannot truncate below the character budget.
            raw = handle.read(_HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS * 4 + 1)
    except OSError:
        return f"{header}Unreadable, content not shown.\n"
    if b"\0" in raw:
        # Git's own heuristic for binary, and a judge gate has nothing to read
        # in the bytes anyway.
        return f"{header}Binary file, content not shown.\n"
    content = raw.decode("utf-8", errors="replace")
    if len(content) > _HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS:
        content = content[:_HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS] + "\n... (file truncated)"
    lines = content.splitlines()
    body = "".join(f"+{line}\n" for line in lines)
    return f"{header}--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n{body}"


def _hook_collect_untracked_diff(repo_root: Path, budget: int) -> str | None:
    """Every untracked file as a new-file diff, up to `budget` characters.

    Whole files only: a partial file is cut at the per-file bound above, and
    once the next one does not fit the budget this stops rather than emitting
    a fragment a judge gate would read as the end of the change. None
    propagates `_hook_untracked_paths`'s own fail sentinel.
    """
    if budget <= 0:
        return ""
    paths = _hook_untracked_paths(repo_root)
    if paths is None:
        return None
    rendered: list[str] = []
    used = 0
    for path in paths:
        hunk = _hook_render_untracked_file(repo_root, path)
        if used + len(hunk) > budget:
            break
        rendered.append(hunk)
        used += len(hunk)
    return "".join(rendered)


class _DiffRange(NamedTuple):
    """A change runs from the commit `base` to the commit `head`, or to the working tree when `head` is None."""

    base: str = "HEAD"
    head: str | None = None

    def git_diff_args(self) -> list[str]:
        """Return the revision arguments `git diff` takes for this range."""
        return [self.base] if self.head is None else [self.base, self.head]


def _hook_collect_diff(repo_root: Path, diff_range: _DiffRange = _DiffRange()) -> str | None:
    """Return the diff over `diff_range` for a judge gate's prompt, or None when Git cannot produce it.

    The diff is capped in length.

    A range ending at the working tree adds every untracked file as a new-file hunk,
    because a change that adds a capability is mostly files Git has never seen.
    A range ending at a commit is read from Git objects alone, so nothing in the working tree reaches it.

    NOTE: None is distinct from an empty diff, and a failure never raises.
    An exception here would stop every other gate in the policy from being evaluated.
    Output is decoded with `errors="replace"`, because a tracked file's bytes need not be valid UTF-8.
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, explicit cwd
            ["git", "diff", *diff_range.git_diff_args()],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    diff = result.stdout
    if diff_range.head is None:
        # Tracked first, and it keeps whatever of the budget it needs: an edit to
        # an existing file is the more precise evidence, since its hunk carries the
        # surrounding code a new file has none of.
        untracked = _hook_collect_untracked_diff(repo_root, _HOOK_JUDGE_MAX_DIFF_CHARS - len(diff))
        if untracked is None:
            return None
        diff += untracked
    if len(diff) > _HOOK_JUDGE_MAX_DIFF_CHARS:
        click.echo(
            f"otari: diff is {len(diff):,} characters, over the {_HOOK_JUDGE_MAX_DIFF_CHARS:,} limit; "
            "judge gates will see only the first that many.",
            err=True,
        )
        diff = diff[:_HOOK_JUDGE_MAX_DIFF_CHARS] + "\n... (diff truncated)"
    return diff


def _hook_build_judge_prompt(rubric: str, diff: str, transcript: str) -> str:
    return _HOOK_JUDGE_PROMPT_TEMPLATE.format(
        rubric=rubric,
        diff=diff or "(no diff collected)",
        transcript=transcript or "(no transcript collected)",
    )


# ~4 characters per token is the usual rule of thumb for English prose (the
# same order of magnitude Anthropic's own docs use for rate-limit planning).
# Not a real tokenizer count: getting an exact one would mean either bundling
# a tokenizer or a network call to a counting endpoint, and this estimate is
# only ever surfaced in the dry-run audit trail, never used for anything that
# needs to be exact.
_HOOK_JUDGE_CHARS_PER_TOKEN_ESTIMATE = 4


def _hook_estimate_tokens(text: str) -> int:
    return len(text) // _HOOK_JUDGE_CHARS_PER_TOKEN_ESTIMATE


def _hook_judge_log_path() -> Path:
    """Where every real judge-gate model call is locally, append-only logged.

    Under the user's home directory, not the repo: a `claude -p` invocation
    is billed against the machine's own subscription regardless of which
    repo triggered it, so the audit trail belongs somewhere that survives a
    `git clean` and is never accidentally committed.
    """
    return Path.home() / ".otari" / "judge-calls.log"


def _hook_judge_workdir() -> Path:
    """Where the judge gate's own `claude -p` call runs, instead of the caller's repo.

    That call's prompt is fully self-contained text (rubric, diff, transcript
    excerpt), so it never needs to run from the repo it is judging. Running it
    there anyway is how a real early version of this recursed into itself: the
    repo's own `.claude/settings.local.json` registers `otari hook` for
    `Stop`, and Claude Code resolves that file by directory, not by "is this
    the top-level session", so an unguarded call whose own `Stop` hook is this
    same command triggered it again, and again.

    A plain isolated directory, not a "disable hooks" flag (`--safe-mode` or
    `--bare`; the latter also breaks OAuth/keychain auth) for one deliberate
    reason: `--safe-mode`/`--bare` foreclose ever attaching a hook to this
    specific call on purpose, which is very nearly the point of a `judge`
    gate calling out to a model at all. A dedicated directory under
    `~/.otari/` (not the shared system temp root, and not the repo being
    judged) is a stable, otari-owned place a future judge-specific hook or
    its own guardrail could live, the same reasoning
    `_hook_judge_log_path` already applies to the audit log. Today it holds
    nothing, so nothing resolves from it: no hooks, since Claude Code walks
    up from `cwd` looking for a `.claude/settings.local.json` and finds none
    there, narrower than `--safe-mode`'s guarantee (project-scoped only, not
    a hypothetical user- or enterprise-level hook), which does not matter
    here because `otari hook setup` only ever writes to a repo's own
    project-scoped settings, never to the user's.
    """
    workdir = Path.home() / ".otari" / "judge-workdir"
    workdir.mkdir(parents=True, exist_ok=True)
    return workdir


# Guards _hook_log_judge_call's own read-modify-write (open, write, close)
# against interleaving: _hook_collect_judge_verdicts invokes multiple gates'
# judge calls concurrently (_HOOK_GATE_MAX_WORKERS), each logging through
# this same function from its own worker thread. A single write() of one
# short line happens to be atomic on a POSIX append-mode fd for anything
# under the platform's own pipe-buffer size, but that is an OS-level
# coincidence this module should not depend on, and does not hold the same
# way on every platform this codebase supports (Windows included).
_HOOK_JUDGE_LOG_LOCK = threading.Lock()


def _hook_log_judge_call(repo_root: Path, gate_id: str, outcome: str, *, detail: str | None = None) -> None:
    """Append one line for a judge-gate model call this process actually attempted (or, in
    `--judge-dry-run`, would have attempted).

    Best-effort: a failure to write this log (a read-only home directory, a
    full disk) must never turn into a failed hook, so any OSError here is
    swallowed rather than propagated. Records only enough to answer "how
    many real model calls has this run, for which gate, and when", plus, for
    a dry-run line, the estimated prompt size: never the rubric, diff,
    transcript, or the model's own output, none of which belongs in a
    plaintext file kept indefinitely.
    """
    try:
        log_path = _hook_judge_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = f"{datetime.now(UTC).isoformat()} repo={repo_root} gate={gate_id!r} outcome={outcome}"
        if detail:
            line += f" detail={detail!r}"
        with _HOOK_JUDGE_LOG_LOCK, log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(line + "\n")
    except OSError:
        pass


# The prompt tells the model to reply with exactly one JSON object, no
# markdown fence, but a model wrapping it in one anyway (```json ... ```)
# is common enough in practice (confirmed against a real `claude -p` call)
# that treating it as a parse failure would report "error" on an answer
# that was, in substance, a real and well-formed verdict.
_HOOK_JUDGE_CODE_FENCE = re.compile(r"^```(?:json)?\s*\n(.*)\n```\s*$", re.DOTALL)


def _hook_strip_judge_code_fence(raw: str) -> str:
    stripped = raw.strip()
    fence_match = _HOOK_JUDGE_CODE_FENCE.match(stripped)
    return fence_match.group(1).strip() if fence_match else stripped


# The exact wording of `claude -p`'s own "prompt is too long" rejection,
# confirmed against a real call, on stdout rather than stderr and with a
# zero-token usage report (the request was rejected before any tokenization
# was billed). Matched case-insensitively as a substring, not parsed further:
# this is a signal to retry smaller, not a value this command needs to carry.
_HOOK_JUDGE_PROMPT_TOO_LONG_MARKER = "prompt is too long"

# The prompt asks for "one or two sentences" but nothing enforces that on
# the model's side, so what a judge gate carries into its verdict is bounded
# here rather than by whatever the model chose to write.
_HOOK_MAX_JUDGE_REASONING_LENGTH = 4_096


# Set in the environment of every model-CLI call `otari hook` and `otari guardrails generate` make, so a
# hook the extension registers inside that call (pi-otari does, user-wide) exits at once rather than
# judging the judge, wherever the call's own working directory sits.
_HOOK_NESTED_ENV = "OTARI_HOOK_IN_JUDGE"


def _hook_nested_env() -> dict[str, str]:
    return {**os.environ, _HOOK_NESTED_ENV: "1"}


def _hook_run_judge_subprocess(
    argv: list[str],
    prompt: str,
    *,
    deadline: float,
    label: str,
    unwrap: Callable[[str], str] | None = None,
) -> tuple[str, str]:
    """Shared tail of every judge-CLI backend's own invocation: run `argv`, parse its
    stdout as the one JSON verdict object the judge prompt demands; return (outcome, reasoning).

    `_hook_call_claude_p`, `_hook_call_codex_exec` and `_hook_call_pi_p` build their own
    `argv` (each backend's own flags are backend-specific: see each
    function's own docstring for why) and hand it here for everything after
    that: launching it, bounding it to what is left of the shared
    `deadline`, and turning its stdout into a verdict. `label` (`"claude
    -p"`/`"codex exec"`/`"pi -p"`) names the backend in every message this produces,
    the only difference in what each backend's own error/success text reads.

    outcome is always one of "pass"/"fail"/"error": a nonzero exit, a
    timeout, or output that is not the single JSON object the prompt demands
    are all "error", carrying the failure detail as reasoning rather than
    raising.

    Runs with `cwd` set to `_hook_judge_workdir()`, never the repo being
    judged: see that function's own docstring for why (a real recursive
    incident) and why that is an isolated directory rather than a
    hooks-disabling flag.

    `deadline` (a `time.monotonic()` timestamp, see
    `_HOOK_JUDGE_TOTAL_BUDGET_SECONDS`) is shared across every gate and retry
    in one run, not a fresh budget per call: already past it, this returns
    "error" without ever touching `subprocess`; still short of it, the
    subprocess timeout is capped to whatever is left, never more than
    `_HOOK_JUDGE_TIMEOUT_SECONDS`.

    `unwrap` takes the answer out of a backend's output envelope before it is read.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "error", "judge time budget exhausted before this call could start"

    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, resolved executable path
            argv,
            input=prompt,
            cwd=_hook_judge_workdir(),
            env=_hook_nested_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=min(_HOOK_JUDGE_TIMEOUT_SECONDS, remaining),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "error", f"{label} did not respond within {min(_HOOK_JUDGE_TIMEOUT_SECONDS, remaining):.0f}s"
    except (OSError, ValueError) as exc:
        # OSError: `_hook_judge_workdir()`'s own `mkdir` (permissions, disk
        # full) or the subprocess launch itself (the binary disappearing
        # between `shutil.which` and this call). ValueError: an embedded NUL
        # byte, which a diff or transcript can carry (confirmed: `subprocess`
        # raises "embedded null byte" for one in an argv element, the reason
        # the prompt goes over stdin above rather than as a trailing
        # argument). Both used to propagate uncaught, exiting `otari hook`
        # before any gate was evaluated, mechanical and required ones
        # included.
        return "error", f"could not run {label} ({exc})"

    stdout = unwrap(result.stdout) if unwrap else result.stdout
    if result.returncode != 0:
        detail = result.stderr.strip() or stdout.strip() or result.stdout.strip()
        return "error", f"{label} exited {result.returncode}: {detail[:500]}"

    try:
        verdict = json.loads(_hook_strip_judge_code_fence(stdout))
    except ValueError:
        return "error", f"{label} did not return valid JSON: {stdout[:500]!r}"

    outcome = verdict.get("outcome") if isinstance(verdict, dict) else None
    reasoning = verdict.get("reasoning") if isinstance(verdict, dict) else None
    if outcome not in ("pass", "fail") or not isinstance(reasoning, str):
        return "error", f"{label} returned an unrecognized verdict shape: {stdout[:500]!r}"

    return outcome, reasoning[:_HOOK_MAX_JUDGE_REASONING_LENGTH]


def _claude_p_usage(envelope: Mapping[str, Any]) -> list[ModelUsage]:
    """What each model a `claude -p` call ran on used, from its JSON envelope's `modelUsage`."""
    by_model = envelope.get("modelUsage")
    if not isinstance(by_model, dict):
        return []

    def tokens(counts: Mapping[str, Any], key: str) -> int:
        value = counts.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0

    return [
        ModelUsage(
            provider="anthropic",
            model=model,
            input_tokens=tokens(counts, "inputTokens"),
            output_tokens=tokens(counts, "outputTokens"),
            cache_read_tokens=tokens(counts, "cacheReadInputTokens"),
            cache_write_tokens=tokens(counts, "cacheCreationInputTokens"),
        )
        for model, counts in by_model.items()
        if isinstance(model, str) and isinstance(counts, dict)
    ]


def _claude_p_answer(stdout: str, usage: list[ModelUsage] | None) -> str:
    """The answer inside `claude -p --output-format json`'s envelope, noting in `usage` what it used.

    Output that is not that envelope is the answer as it stands.
    """
    try:
        envelope = json.loads(stdout)
    except ValueError:
        return stdout
    if not isinstance(envelope, dict) or envelope.get("type") != "result":
        return stdout
    if usage is not None:
        usage.extend(_claude_p_usage(envelope))
    answer = envelope.get("result")
    return answer if isinstance(answer, str) else ""


def _hook_call_claude_p(
    claude_path: str, model: str, prompt: str, *, deadline: float, usage: list[ModelUsage] | None = None
) -> tuple[str, str]:
    """One `claude -p --model <model>` invocation; return (outcome, reasoning).

    `claude -p`'s own "prompt is too long" rejection exits nonzero with the
    message on stdout, not stderr (confirmed against a real call), which is
    why `_hook_run_judge_subprocess` falls back to stdout for its own error
    detail when stderr is empty.

    `--tools ""` and `--strict-mcp-config`: this call's own prompt embeds the
    diff and transcript verbatim, both attacker-influenceable (a crafted diff
    or transcript could talk the model into more than a verdict; see the
    `judge` gate type's own docstring on this), and it never needs a tool to
    do its one job (read a prompt, emit one JSON object). `--tools ""`
    disables every built-in tool; `--strict-mcp-config` with no `--mcp-config`
    means no MCP server loads either, including one configured for the
    repo being judged. Confirmed this still produces a normal verdict (and,
    since it skips loading tool/MCP definitions into the system prompt,
    measured cheaper than the same call without these flags).

    `--output-format json` wraps the answer with the tokens the call used, noted in `usage`.
    """
    argv = [claude_path, "--model", model, "--tools", "", "--strict-mcp-config", "--output-format", "json", "-p"]
    return _hook_run_judge_subprocess(
        argv, prompt, deadline=deadline, label="claude -p", unwrap=lambda stdout: _claude_p_answer(stdout, usage)
    )


def _hook_call_codex_exec(codex_path: str, model: str | None, prompt: str, *, deadline: float) -> tuple[str, str]:
    """One `codex exec -` invocation; return (outcome, reasoning).

    `model` is `None` when `--judge-model`/`OTARI_HOOK_JUDGE_MODEL` named
    none specifically (see
    `_HOOK_JUDGE_DEFAULT_MODEL`'s own comment on why this backend gets no
    hardcoded "small model" default the way `claude` does): `--model` is then
    left off the invocation entirely, letting Codex fall back to whatever
    model this account already has configured as its own default, rather
    than risk naming one this build/account might reject outright.

    Codex's own non-interactive one-shot mode: the prompt goes over stdin
    (`-` in place of a positional prompt argument, `codex exec`'s own way of
    reading one), matching `_hook_call_claude_p`'s own choice for the same
    reason (a diff or transcript can carry an embedded NUL byte, which
    `subprocess` rejects in an argv element but not in piped input).

    `--sandbox read-only` and `--ask-for-approval never` keep this call from
    taking any action even if the model attempts one: this call's own prompt
    embeds the diff and transcript verbatim, both attacker-influenceable (see
    JudgeGate's own docstring on this), and Codex documents no flag to drop
    tool/MCP definitions from the prompt entirely the way `_hook_call_claude_p`'s
    `--tools ""`/`--strict-mcp-config` do, so this only bounds what an
    attempted tool call could *do*, not whether the model attempts one; the
    isolated `_hook_judge_workdir()` this runs in already limits what a
    read-only sandboxed attempt could see either way. `--skip-git-repo-check`
    because that workdir is a plain directory, not a repository, and
    `--ephemeral` so this one-shot call leaves no rollout file behind for a
    future Stop event's own transcript scan to mistake for real session
    evidence.

    outcome is always one of "pass"/"fail"/"error", the same contract
    `_hook_call_claude_p` returns: `codex exec` prints only the final agent
    message to stdout, progress to stderr, matched here by parsing that
    stdout as the single JSON object the prompt demands.

    No equivalent to `_hook_call_claude_p`'s "prompt is too long" retry:
    Codex's own rejection wording for an oversize prompt has not been
    confirmed against a real call, so `_hook_run_judge` never applies that
    retry to this backend rather than match a marker string that might never
    fire.
    """
    argv = [codex_path, "exec", "-"]
    if model is not None:
        argv += ["--model", model]
    argv += [
        "--sandbox",
        "read-only",
        "--ask-for-approval",
        "never",
        "--skip-git-repo-check",
        "--ephemeral",
        "--color",
        "never",
    ]
    return _hook_run_judge_subprocess(argv, prompt, deadline=deadline, label="codex exec")


def _pi_print_argv(pi_path: str, model: str | None, *, judge: bool) -> list[str]:
    """argv for one non-interactive pi call: shared by the judge and `guardrails generate` backends.

    `--mode json` rather than plain text: a reasoning model's thinking can
    land in pi's plain-text print output ahead of the answer (seen with
    gpt-oss-120b), which a verdict parser cannot tell from the answer itself.
    JSON mode emits one event per line with thinking and text as separate
    content blocks; `_pi_final_text` keeps only the answer.

    An explicit model is passed through as given, as a pi `--model` pattern
    (`otari/<id>`, or any other provider pi knows). With none, a judge call
    (`judge`) gets `_HOOK_PI_JUDGE_DEFAULT_MODEL` on the Otari provider, and a
    `guardrails generate` call gets pi's own configured default, as the claude
    and codex backends do there.
    """
    argv = [
        pi_path,
        "-p",
        "--mode",
        "json",
        "--no-tools",
        "--no-session",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--offline",
    ]
    if model is not None:
        argv += ["--model", model]
    elif judge:
        argv += ["--provider", _HOOK_PI_JUDGE_DEFAULT_PROVIDER, "--model", _HOOK_PI_JUDGE_DEFAULT_MODEL]
    return argv


def _pi_final_text(stdout: str) -> str:
    """The last assistant message's text from pi's `--mode json` event stream.

    pi exits 0 even when the model call itself failed (an API 400, an
    unknown model): that shows up only as the assistant message's own
    `stopReason: "error"` and `errorMessage`, returned here as the text so
    the caller's own "not valid JSON" error carries the real reason. Output
    with no assistant message at all is returned unchanged for the same
    reason.
    """
    final: dict[str, Any] | None = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") != "message_end":
            continue
        message = event.get("message")
        if isinstance(message, dict) and message.get("role") == "assistant":
            final = message
    if final is None:
        return stdout
    if final.get("stopReason") == "error":
        return f"pi error: {final.get('errorMessage') or 'unknown error'}"
    content = final.get("content")
    if not isinstance(content, list):
        return ""
    return "".join(
        block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
    )


def _hook_call_pi_p(pi_path: str, model: str | None, prompt: str, *, deadline: float) -> tuple[str, str]:
    """One `pi -p` invocation; return (outcome, reasoning).

    `model` is `None` when `--judge-model`/`OTARI_HOOK_JUDGE_MODEL` named
    none specifically: `_HOOK_PI_JUDGE_DEFAULT_MODEL` is then used (see its
    comment, and `_pi_print_argv` for the full argv and why it is JSON mode).

    The prompt goes over stdin with no positional message: pi's print mode
    prepends piped stdin to the first prompt (docs/cli.md, "Piped stdin"),
    so stdin alone is the whole prompt, and, as for the other backends, a
    diff or transcript with an embedded NUL byte survives stdin but not an
    argv element.

    `--no-tools` leaves the model nothing to call, since this prompt embeds
    the diff and transcript verbatim and both are attacker-influenceable (see
    JudgeGate's own docstring). `--no-session` leaves no session file behind,
    and `--no-skills`, `--no-prompt-templates` and `--no-context-files` keep
    the call from loading the user's own skills, templates, AGENTS.md or
    CLAUDE.md, which would only add noise to a one-shot classification.
    `--offline` skips pi's startup network work (model catalog refresh).

    Unlike `_hook_call_claude_p`, this does not turn extensions off, on
    purpose: the pi-otari extension is installed user-wide and has to load
    here so a model routed through Otari resolves. That extension also
    registers `otari hook --harness pi` on pi's Stop event, so this call
    would re-enter the hook were nothing else in the way. What stops the loop
    is `_HOOK_NESTED_ENV`, which this call's environment carries and which
    makes the nested `otari hook` exit 0 at once, even where `$HOME` is itself
    a repository whose guardrail has a judge gate.

    outcome is always one of "pass"/"fail"/"error", the same contract
    `_hook_call_claude_p` returns, parsed from pi's stdout. No "prompt is too
    long" retry: pi's own wording for it is unconfirmed, so
    `_hook_run_judge` never applies that retry to this backend.
    """
    return _hook_run_judge_subprocess(
        _pi_print_argv(pi_path, model, judge=True), prompt, deadline=deadline, label="pi -p", unwrap=_pi_final_text
    )


# Binary name `shutil.which` resolves for each judge_cli backend.
# _hook_run_judge's own inline dispatch (not a dict of the two caller
# functions: their `model` parameter is optional for codex, required for
# claude, and a dict's value type would otherwise have to widen to the union
# of both, losing the distinction a type checker could otherwise hold onto)
# picks which one to call.
_JUDGE_CLI_BINARY_NAMES = {"claude": "claude", "codex": "codex", "pi": "pi"}

# Which judge_cli backend a gate gets when neither it nor --judge-cli names
# one: whichever CLI the harness actually invoking this hook run is itself
# built on. See _hook_collect_judge_verdicts for the full precedence order.
# pi prefers its own CLI (so the user's configured pi model and any
# Otari routing apply), then whichever of the other two is installed.
_JUDGE_CLI_DEFAULT_BY_HARNESS = {"claude-code": ("claude",), "codex": ("codex",), "pi": ("pi", "claude", "codex")}


def _hook_resolve_judge_cli(candidates: tuple[str, ...]) -> tuple[str, str] | None:
    """First of `candidates` (in that order) whose own binary is found on PATH; None if none are."""
    for name in candidates:
        binary = shutil.which(_JUDGE_CLI_BINARY_NAMES[name])
        if binary:
            return name, binary
    return None


def _parse_judge_cli(ctx: click.Context, param: click.Parameter, value: str | None) -> tuple[str, ...] | None:
    """Parse `--judge-cli`/`OTARI_HOOK_JUDGE_CLI`: a comma-separated, ordered judge_cli override.

    None (unset) means "no session-wide override": a gate's own `judge_cli`
    still wins over it either way, and a gate naming none of its own falls
    back to the invoking harness's own default (`_JUDGE_CLI_DEFAULT_BY_HARNESS`).
    """
    if value is None:
        return None
    names = tuple(name.strip() for name in value.split(",") if name.strip())
    unsupported = [name for name in names if name not in _JUDGE_CLI_BINARY_NAMES]
    if not names or unsupported:
        raise click.BadParameter(
            f"must be a comma-separated list of: {', '.join(sorted(_JUDGE_CLI_BINARY_NAMES))} (got {value!r})."
        )
    return names


def _hook_run_judge(
    rubric: str,
    diff: str,
    transcript: str,
    *,
    judge_cli: tuple[str, ...],
    model: str | None,
    deadline: float,
    dry_run: bool = False,
    usage: list[ModelUsage] | None = None,
) -> tuple[str, str]:
    """Invoke the first available `judge_cli` backend for one judge gate's rubric; return (outcome, reasoning).

    Otari itself never calls a model (see JudgeGate's own docstring); this is
    that call, made locally against whatever subscription the resolved CLI
    itself is signed into, not billed through Otari.

    `model` is the caller's own explicit choice (`--judge-model`/
    `OTARI_HOOK_JUDGE_MODEL`), or `None` for "no explicit choice, use this
    backend's own default": `claude` gets `_HOOK_JUDGE_DEFAULT_MODEL`
    (Haiku); `pi` gets `_HOOK_PI_JUDGE_DEFAULT_MODEL` on the Otari provider;
    `codex` gets none at all, `_hook_call_codex_exec` then omitting `--model`
    entirely (see `_HOOK_JUDGE_DEFAULT_MODEL`'s own comment on why). Resolved after `judge_cli`, not before:
    which default applies depends on which backend actually gets picked.

    `judge_cli` is the already-resolved preference order for this one gate
    (a gate's own `judge_cli`, else `--judge-cli`/`OTARI_HOOK_JUDGE_CLI`, else
    the invoking harness's own default; see `_hook_collect_judge_verdicts`).
    `_hook_resolve_judge_cli` picks the first entry whose own binary is on
    PATH; this is what lets a gate listing `judge_cli: [claude, codex]` still
    get a verdict on a machine with only one of the two installed, and what
    makes a bare, single-entry list behave exactly as a hardcoded "claude"
    always did before this existed.

    `dry_run` skips the real call entirely, before ever touching `shutil.which`
    or `subprocess`: the wire contract has no fourth outcome to spell "this
    was never really run", so it reports the same `"error"` a real failed
    call would, with a `reasoning` that says so explicitly and estimates the
    prompt's size, never `"pass"`/`"fail"`, which would misrepresent a
    verdict nothing actually produced. `deadline` (see
    `_HOOK_JUDGE_TOTAL_BUDGET_SECONDS`) is passed through to both attempts
    below unchanged either way, since it is one shared budget across the
    whole run, not a fresh one per call.

    A "prompt is too long" rejection retries once with `transcript` dropped
    entirely: the transcript is supplementary "why" context for a judge
    rubric, the diff is the primary evidence, so a diff-only retry is a
    strictly better fallback than reporting no verdict at all. Only for that
    specific rejection, only once, and only against the `claude` backend
    (`_hook_call_codex_exec`'s own docstring says why Codex gets no
    equivalent yet): any other failure, or a rejection that persists with no
    transcript left to drop, reports "error" as it always has.

    `usage` collects what each call used, where the backend says (only `claude` does).
    """
    if dry_run:
        prompt = _hook_build_judge_prompt(rubric, diff, transcript)
        estimated_tokens = _hook_estimate_tokens(prompt)
        return (
            "error",
            f"--judge-dry-run: real {'/'.join(judge_cli)} call skipped; prompt would have been "
            f"{len(prompt):,} chars (~{estimated_tokens:,} tokens estimated at "
            f"~{_HOOK_JUDGE_CHARS_PER_TOKEN_ESTIMATE} chars/token).",
        )

    resolved = _hook_resolve_judge_cli(judge_cli)
    if resolved is None:
        tried = ", ".join(_JUDGE_CLI_BINARY_NAMES[name] for name in judge_cli)
        return "error", f"none of the configured judge CLI(s) were found on PATH: {tried}"
    backend, binary_path = resolved

    def call(prompt_text: str) -> tuple[str, str]:
        if backend == "claude":
            return _hook_call_claude_p(
                binary_path,
                model if model is not None else _HOOK_JUDGE_DEFAULT_MODEL,
                prompt_text,
                deadline=deadline,
                usage=usage,
            )
        if backend == "pi":
            return _hook_call_pi_p(binary_path, model, prompt_text, deadline=deadline)
        return _hook_call_codex_exec(binary_path, model, prompt_text, deadline=deadline)

    outcome, reasoning = call(_hook_build_judge_prompt(rubric, diff, transcript))
    if (
        backend == "claude"
        and outcome == "error"
        and transcript
        and _HOOK_JUDGE_PROMPT_TOO_LONG_MARKER in reasoning.lower()
    ):
        outcome, reasoning = call(_hook_build_judge_prompt(rubric, diff, ""))
    return outcome, reasoning


class _GateRun(NamedTuple):
    """When a judge or verifier gate ran, and what a judge's model calls used."""

    started_ns: int
    ended_ns: int
    usage: tuple[ModelUsage, ...] = ()


def _usage_by_model(usages: list[ModelUsage]) -> tuple[ModelUsage, ...]:
    """One gate's model calls, a retry's tokens added in, as one total per model, the most used first."""
    totals: dict[tuple[str, str], ModelUsage] = {}
    for usage in usages:
        key = (usage.provider, usage.model)
        seen = totals.get(key)
        totals[key] = (
            usage
            if seen is None
            else ModelUsage(
                provider=usage.provider,
                model=usage.model,
                input_tokens=seen.input_tokens + usage.input_tokens,
                output_tokens=seen.output_tokens + usage.output_tokens,
                cache_read_tokens=seen.cache_read_tokens + usage.cache_read_tokens,
                cache_write_tokens=seen.cache_write_tokens + usage.cache_write_tokens,
            )
        )
    return tuple(
        sorted(
            totals.values(),
            key=lambda usage: usage.input_tokens + usage.output_tokens + usage.cache_read_tokens,
            reverse=True,
        )
    )


class _JudgedChange(NamedTuple):
    """A judge gate reads a change's paths, its diff and, for a session, the transcript that made it."""

    repo_root: Path
    changed_paths: list[str]
    diff_range: _DiffRange = _DiffRange()
    transcript_path: str | None = None


class _JudgeSettings(NamedTuple):
    """One judge run uses a gate cap, a model, a dry-run flag, a transcript format and a CLI fallback order.

    `max_gates` is how many applicable gates the run evaluates.
    It has no default, so a caller cannot drop the configured cap by accident.
    """

    max_gates: int
    model: str | None = None
    dry_run: bool = False
    harness: str = "claude-code"
    cli_override: tuple[str, ...] | None = None


def _hook_collect_judge_verdicts(
    spec: PolicySpec, change: _JudgedChange, settings: _JudgeSettings, runs: dict[str, _GateRun] | None = None
) -> list[JudgeVerdict]:
    """Run the highest-priority applicable judge gates, up to `settings.max_gates`, one model-CLI call each,
    up to `_HOOK_GATE_MAX_WORKERS` of them concurrently.

    Reads `rubric`/`when_changed` off the already-parsed policy the caller
    evaluates below, so there is one parse of a guardrail per hook event and
    no way for the gates judged here to differ from the gates checked there.

    A judge gate with `when_changed` is skipped locally, before ever reading
    the diff/transcript or shelling out to `claude -p`, when none of
    `change.changed_paths` matches its globs (`domain.evaluators.matched_changed_paths`,
    the same grammar `evaluate_judge`'s own applicability check uses). This
    skips work only: submitting no verdict
    for a skipped gate resolves `not_applicable` there independently, the
    same as it would if this function ran the model call and got `pass`
    anyway. A gate with no `when_changed` at all keeps its unconditional,
    every-Stop-event behavior.

    `settings.dry_run` runs everything except the model call itself, audit lines included.
    The audit log therefore counts the calls a real run would make.

    `settings.harness` picks the transcript format `change.transcript_path` is read as,
    Claude Code's Message-API transcript or Codex's rollout JSONL.
    It also supplies the default judge CLI order (`_JUDGE_CLI_DEFAULT_BY_HARNESS`) for a gate that names none.
    Precedence, most specific first, is the gate's own `JudgeGate.judge_cli`, then `settings.cli_override`,
    then that harness default.
    A list naming more than one CLI is an ordered fallback, and the first one found on PATH is invoked.

    Gates run concurrently (a `ThreadPoolExecutor`, not `asyncio`: each
    worker's own time is spent blocked inside `subprocess.run`, ordinary
    blocking I/O a thread waits on fine, not a coroutine-friendly awaitable),
    capped at `_HOOK_GATE_MAX_WORKERS` at once. `_hook_log_judge_call` is
    safe to call from every worker thread (`_HOOK_JUDGE_LOG_LOCK`); nothing
    else a worker touches is shared mutable state (`diff`/`transcript`/
    `deadline` are read-only from every worker's own perspective, and
    `_hook_judge_workdir()` is a directory each `claude -p`/`codex exec`
    subprocess uses independently, not a file the workers write themselves).
    The returned list keeps the order the gates run in:
    `ThreadPoolExecutor.map` yields results in the order its inputs were
    given, not completion order.
    Each gate past `settings.max_gates` makes no model call.
    Its `not_run` verdict names the cap, and comes after the verdicts of the gates that ran.
    `runs` collects when each gate that ran did, and what its model calls used.
    """
    changed_paths_tuple = tuple(change.changed_paths)
    judge_gates = by_priority(
        [
            gate
            for gate in spec.gates
            if isinstance(gate, JudgeGate)
            and (not gate.when_changed or matched_changed_paths(gate.when_changed, changed_paths_tuple))
        ]
    )
    if not judge_gates:
        return []
    skipped: list[JudgeVerdict] = []
    overflow = judge_gates[settings.max_gates :]
    if overflow:
        over_the_cap = (
            f"{len(judge_gates)} judge gates applied, over the limit of {settings.max_gates} one run evaluates."
        )
        if settings.max_gates < _HOOK_JUDGE_MAX_GATES_CEILING:
            over_the_cap += (
                f" Raise it with --max-judges or OTARI_HOOK_MAX_JUDGES, up to {_HOOK_JUDGE_MAX_GATES_CEILING}."
            )
        else:
            over_the_cap += " That is the highest limit allowed."
        skipped = [JudgeVerdict(gate_id=gate.id, outcome="not_run", reasoning=over_the_cap) for gate in overflow]
        click.echo(
            f"otari: {over_the_cap} Skipping the lowest priority: {', '.join(gate.id for gate in overflow)}.",
            err=True,
        )
        judge_gates = judge_gates[: settings.max_gates]

    # None (collection genuinely failed: no HEAD, git missing, a timeout) is
    # kept distinct from "" (collected, and there is none) until the loop
    # below: collapsing them here, as `_hook_collect_diff(repo_root) or ""`
    # used to, sends the model a diff-less prompt indistinguishable from a
    # real empty one, and a model asked to judge a change it cannot see can
    # (and, verified against a real call, does) still say "pass".
    diff = _hook_collect_diff(change.repo_root, change.diff_range)
    diff_collection_failed = diff is None
    diff = diff or ""
    extract_transcript = (
        _hook_extract_codex_judge_transcript if settings.harness == "codex" else _hook_extract_judge_transcript
    )
    transcript = extract_transcript(Path(change.transcript_path)) if change.transcript_path else ""
    if len(transcript) > _HOOK_JUDGE_MAX_TRANSCRIPT_CHARS:
        click.echo(
            f"otari: transcript is {len(transcript):,} characters, over the "
            f"{_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS:,} limit; judge gates will see only the most recent that many.",
            err=True,
        )
        # Tail, not head: the most recent turns are the ones that produced
        # the change under judgment, the same "keep what's still relevant"
        # tradeoff _bound_commands_for_submission makes by dropping the
        # oldest commands first.
        transcript = transcript[-_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS:]

    # One deadline for the whole run, computed once, not a fresh budget per
    # gate: see _HOOK_JUDGE_TOTAL_BUDGET_SECONDS for why a per-call cap alone
    # does not bound the total, and why that total must stay under Claude
    # Code's own outer hook timeout.
    deadline = time.monotonic() + _HOOK_JUDGE_TOTAL_BUDGET_SECONDS

    def run_one(gate: JudgeGate) -> JudgeVerdict:
        # Logged before the call, not after: a hung or killed model-CLI
        # invocation must still show up in the audit trail rather than
        # silently vanishing along with the process that would have logged
        # its outcome.
        _hook_log_judge_call(change.repo_root, gate.id, "invoking")
        started_ns = time.time_ns()
        usage: list[ModelUsage] = []
        if diff_collection_failed:
            # No model call at all: a diff this gate cannot see is not
            # evidence to judge against, and every other pre-flight failure
            # here (no configured judge_cli found on PATH, an exhausted time
            # budget) already reports "error" without one either.
            outcome, reasoning = "error", "could not collect the diff to judge"
        else:
            judge_cli = (
                gate.judge_cli
                or settings.cli_override
                or _JUDGE_CLI_DEFAULT_BY_HARNESS.get(settings.harness, ("claude",))
            )
            outcome, reasoning = _hook_run_judge(
                gate.rubric,
                diff,
                transcript,
                judge_cli=judge_cli,
                model=settings.model,
                deadline=deadline,
                dry_run=settings.dry_run,
                usage=usage,
            )
        if runs is not None:
            runs[gate.id] = _GateRun(started_ns, time.time_ns(), _usage_by_model(usage))
        _hook_log_judge_call(change.repo_root, gate.id, outcome, detail=reasoning if settings.dry_run else None)
        return JudgeVerdict(gate_id=gate.id, outcome=cast(_VerdictOutcome, outcome), reasoning=reasoning)

    with ThreadPoolExecutor(max_workers=min(len(judge_gates), _HOOK_GATE_MAX_WORKERS)) as executor:
        return [*executor.map(run_one, judge_gates), *skipped]


# A verifier script is expected to be fast and deterministic (a grep, a lint
# rule, a small local test), not a model call, so this is bounded an order of
# magnitude tighter than the judge gate's own per-call timeout
# (_HOOK_JUDGE_TIMEOUT_SECONDS). One call taking this long is already a sign
# something is wrong, not a slow-but-normal case to accommodate.
_HOOK_CHECK_TIMEOUT_SECONDS = 30

# Each verifier gate costs one subprocess run, not a near-instant pattern
# match, so an unbounded gate count must not turn one Stop event into
# unbounded wall-clock.
_HOOK_CHECK_MAX_GATES_PER_RUN = 20

# One shared elapsed-time budget across every verifier gate in one run,
# the same shape _HOOK_JUDGE_TOTAL_BUDGET_SECONDS takes, scaled down for the
# same reason _HOOK_CHECK_TIMEOUT_SECONDS is: verifier scripts are expected
# to run in seconds, not minutes, and this budget still has to leave margin
# under Claude Code's own 600s Stop-hook default alongside whatever judge
# gates already claimed out of that same 600s in this run.
_HOOK_CHECK_TOTAL_BUDGET_SECONDS = 60

# What a verifier writes to stdout is unbounded, so the detail it carries
# into its verdict is bounded here, the same way a judge gate's reasoning is.
_HOOK_MAX_CHECK_DETAIL_LENGTH = 4_096


class _VerifierScope(NamedTuple):
    """Where a verifier gate's script path resolves, and the directory the script must stay inside.

    `base_label` and `boundary_label` are the display forms of the two paths.
    `origin` is who owns the gate, which decides whether a symlink may lead out of `boundary`.
    """

    base: Path
    boundary: Path
    base_label: str
    boundary_label: str
    origin: GuardrailOrigin


def _verifier_scope(repo_root: Path, origin: GuardrailOrigin) -> _VerifierScope:
    """The scope of a verifier script: the repo root for a repo gate, `~/.otari/verifiers/` for a user-level gate."""
    if origin is GuardrailOrigin.USER:
        home = Path.home()
        return _VerifierScope(home, home / USER_VERIFIER_DIR, "~/", f"~/{USER_VERIFIER_DIR}/", origin)
    return _VerifierScope(repo_root, repo_root, "", "the repo root", origin)


def _verifier_scopes(origins: Mapping[str, GuardrailOrigin], guardrail_root: Path) -> dict[str, _VerifierScope]:
    """Return each gate's verifier scope by gate ID, for a guardrail whose repo files live in `guardrail_root`."""
    return {gate_id: _verifier_scope(guardrail_root, origin) for gate_id, origin in origins.items()}


# NOTE: Without POSIX file ownership (Windows), a user-level verifier's target must stay inside its boundary.
_HAS_FILE_OWNERS = hasattr(os, "getuid")


class _VerifierRefusedError(Exception):
    """A verifier script that its scope's rules refuse to run."""


def _outside_boundary(scope: _VerifierScope, verifier: str) -> _VerifierRefusedError:
    return _VerifierRefusedError(f"verifier {verifier!r} resolves outside {scope.boundary_label}")


def _resolve_verifier(scope: _VerifierScope, verifier: str) -> Path:
    """Return the script `verifier` names, or raise `_VerifierRefusedError` when the scope refuses it.

    A repo gate's script must resolve inside the repo, because a cloned repo is less trusted than its user.
    A user-level gate's path must stay inside `~/.otari/verifiers/` before any symlink is followed.
    This lets the user link a script in from a dotfiles checkout.
    The target must be a regular file that the user owns and that group and others cannot write.
    """
    if scope.origin is GuardrailOrigin.USER:
        return _resolve_user_verifier(scope, verifier)
    script_path = (scope.base / verifier).resolve()
    if not script_path.is_relative_to(scope.boundary.resolve()):
        raise _outside_boundary(scope, verifier)
    return script_path


def _resolve_user_verifier(scope: _VerifierScope, verifier: str) -> Path:
    boundary = Path(os.path.normpath(scope.boundary))
    path = Path(os.path.normpath(scope.base / verifier))
    if not path.is_relative_to(boundary):
        raise _outside_boundary(scope, verifier)
    target = path.resolve()
    subject = f"verifier {verifier!r}" if target == path else f"verifier {verifier!r} resolves to {target}, which"
    if not _HAS_FILE_OWNERS and not target.is_relative_to(boundary.resolve()):
        raise _VerifierRefusedError(f"{subject} is outside {scope.boundary_label}")
    try:
        status = target.stat()
    except FileNotFoundError:
        raise _VerifierRefusedError(f"{subject} does not exist") from None
    except OSError as exc:
        raise _VerifierRefusedError(f"{subject} cannot be checked: {exc.strerror or exc}") from exc
    if not stat.S_ISREG(status.st_mode):
        raise _VerifierRefusedError(f"{subject} is not a regular file")
    if not _HAS_FILE_OWNERS:
        return target
    # NOTE: Only the target file is checked, not the directories above it.
    if status.st_uid != os.getuid():
        raise _VerifierRefusedError(f"{subject} is owned by another user")
    if status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise _VerifierRefusedError(f"{subject} is writable by group or others")
    return target


def _hook_run_check_verifier(
    repo_root: Path, verifier: str, *, scope: _VerifierScope, deadline: float
) -> tuple[str, str]:
    """Run one verifier gate's verifier script; return (outcome, detail).

    The exit-code contract is fixed, not something a caller or this command
    decides: 0 is "pass", 1 is "fail", anything else -- a different exit
    code, a crash, a missing or non-executable script -- is "error". This is
    what lets `enforcement: required` genuinely block for this gate type,
    unlike `judge`: the contract is reproducible, not a model's opinion.

    Before it runs, `verifier` is resolved against `scope.base` and checked by `_resolve_verifier`.
    The policy parser rejects an absolute path, but a relative path can still climb out with enough `..` segments.
    The scope can lie outside `repo_root`, as a user-level gate's `~/.otari/verifiers/` does.

    No sandboxing beyond that check, and no guard requiring the script to
    predate the diff under check, deliberately: see VerifierGate's own
    docstring and cli/docs/agent-guardrails.md for why. `cwd` is the repo root, so a
    verifier that wants to inspect the working tree (`git diff`, `git
    status`, a plain file scan) can do so exactly the way a Makefile target
    or a pre-commit hook already checked into the repo would.

    Captured stdout, capped at `_HOOK_MAX_CHECK_DETAIL_LENGTH`, is the
    verdict's detail regardless of outcome; stderr is not read, since the
    wire contract has no separate slot for it and stdout is what a verifier
    author is expected to write the human-readable reason to. It is decoded
    as UTF-8 with `errors="replace"` for the same reason
    `_hook_collect_diff` does it: a verifier that echoes a tracked file's
    own bytes can emit something that is not valid UTF-8, and strict
    decoding raises `UnicodeDecodeError` from inside `subprocess` itself,
    which would escape this function and take every other gate in the
    policy down with it.

    The verifier leads a process group of its own (`start_new_session`) so
    that the timeout reaches its descendants too. Stopping the verifier alone
    leaves anything it backgrounded running, still holding the stdout and
    stderr pipes it inherited, past both this call's cap and the whole run's
    shared budget; on a platform whose timeout cleanup reads those pipes
    (Windows) that is a hang, and everywhere it is at least an orphan the
    gate spawned and never reclaimed.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "error", "check time budget exhausted before this verifier could run"

    try:
        script_path = _resolve_verifier(scope, verifier)
    except _VerifierRefusedError as exc:
        return "error", str(exc)

    if not script_path.is_file():
        return "error", f"verifier {verifier!r} does not exist"

    timeout = min(_HOOK_CHECK_TIMEOUT_SECONDS, remaining)
    try:
        process = subprocess.Popen(  # noqa: S603 - no shell, resolved path checked against its scope above
            [str(script_path)],
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
    except OSError as exc:
        # A script that is not executable, has no shebang, or does not exist
        # by the time exec actually runs (a race after the is_file() check
        # above) all raise OSError here rather than letting a crashed
        # subprocess look any different from a script that genuinely ran
        # and exited nonzero.
        return "error", f"could not run verifier {verifier!r}: {exc}"

    with process:
        try:
            stdout, _stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _hook_kill_process_group(process)
            process.communicate()
            return "error", f"verifier did not respond within {timeout:.0f}s"

    detail = stdout[:_HOOK_MAX_CHECK_DETAIL_LENGTH]
    if process.returncode == 0:
        return "pass", detail
    if process.returncode == 1:
        return "fail", detail
    return "error", detail or f"verifier exited with status {process.returncode}"


def _hook_kill_process_group(process: subprocess.Popen[str]) -> None:
    """SIGKILL a timed-out verifier along with anything it left running.

    The verifier was started in a session of its own, so one `killpg` reaches
    a background child too, which is the point: `process.kill()` alone leaves
    such a child running with the captured pipes still open. SIGKILL, not
    SIGTERM, because a verifier that ignored the deadline has already had its
    chance to exit. Falls back to killing the verifier alone where there are
    no process groups (Windows) or where the group is already gone.
    """
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        return
    except (AttributeError, OSError):
        pass
    try:
        process.kill()
    except OSError:
        pass


def _hook_collect_check_verdicts(
    spec: PolicySpec,
    repo_root: Path,
    changed_paths: list[str],
    scopes: Mapping[str, _VerifierScope],
    runs: dict[str, _GateRun] | None = None,
) -> list[CheckVerdict]:
    """Run every applicable verifier gate's verifier locally; return check_results.

    `scopes` says, per gate ID, where its script is looked up.
    Every script runs with `repo_root` as its working directory.

    Structured exactly like `_hook_collect_judge_verdicts`, and reads its
    gates off the same already-parsed policy the caller evaluates below.

    A gate with `when_changed` is skipped locally, before ever running its
    verifier, when none of `changed_paths` matches its globs
    (`domain.evaluators.matched_changed_paths`, the same grammar
    `evaluate_verifier`'s own applicability check uses server-side): the
    same local optimization `_hook_collect_judge_verdicts` already applies to
    a judge gate's own `when_changed`. A gate with no `when_changed` at all
    keeps its unconditional, every-Stop-event behavior.

    Verifiers run concurrently too, the same `ThreadPoolExecutor`/
    `_HOOK_GATE_MAX_WORKERS` shape `_hook_collect_judge_verdicts` uses and for
    the same reason (see that function's own docstring); `_hook_run_check_verifier`
    already runs each verifier in its own subprocess with its own timeout, so
    nothing here needs a lock the way judge gates' shared audit log does.
    This does shift a real assumption onto verifier authors, though: two or
    more `verifier` gates applicable to the same Stop event now run at
    the same time against the same working tree, not one after another, so a
    verifier that is not safe under that (one that writes to a fixed
    temporary path another verifier might also use, or that mutates the
    working tree itself rather than only reading it, e.g. `git stash`) can
    now race in a way it could not before this build. `.otari/verifiers/`
    in this repo only ever reads the tree (`git status`/`git diff`, a file
    scan), which is safe under concurrency for free; a verifier that needs to
    write should not assume it is the only one running.

    `runs` collects when each verifier ran.
    """
    changed_paths_tuple = tuple(changed_paths)
    check_gates = by_priority(
        [
            gate
            for gate in spec.gates
            if isinstance(gate, VerifierGate)
            and (not gate.when_changed or matched_changed_paths(gate.when_changed, changed_paths_tuple))
        ]
    )
    if not check_gates:
        return []
    if len(check_gates) > _HOOK_CHECK_MAX_GATES_PER_RUN:
        skipped = [gate.id for gate in check_gates[_HOOK_CHECK_MAX_GATES_PER_RUN:]]
        click.echo(
            f"otari: {len(check_gates):,} verifier gates in this guardrail, over the "
            f"{_HOOK_CHECK_MAX_GATES_PER_RUN:,} limit; skipping the lowest priority: {', '.join(skipped)}.",
            err=True,
        )
        check_gates = check_gates[:_HOOK_CHECK_MAX_GATES_PER_RUN]

    # One deadline for the whole run, computed once, not a fresh budget per
    # gate: see _HOOK_CHECK_TOTAL_BUDGET_SECONDS for why a per-call cap alone
    # does not bound the total.
    deadline = time.monotonic() + _HOOK_CHECK_TOTAL_BUDGET_SECONDS

    def run_one(gate: VerifierGate) -> CheckVerdict:
        started_ns = time.time_ns()
        outcome, detail = _hook_run_check_verifier(repo_root, gate.verifier, scope=scopes[gate.id], deadline=deadline)
        if runs is not None:
            runs[gate.id] = _GateRun(started_ns, time.time_ns())
        return CheckVerdict(gate_id=gate.id, outcome=cast(_VerdictOutcome, outcome), detail=detail)

    with ThreadPoolExecutor(max_workers=min(len(check_gates), _HOOK_GATE_MAX_WORKERS)) as executor:
        return list(executor.map(run_one, check_gates))


# When this process began loading the CLI, set by the console script, so a check's
# report counts the hook's own startup. A command invoked in process has none.
_process_loaded_ns: int | None = None


def time_checks_from(loaded_ns: int) -> None:
    global _process_loaded_ns  # noqa: PLW0603 - set once, by the console script, before any command runs
    _process_loaded_ns = loaded_ns


def _stdin_is_a_terminal() -> bool:
    """Whether this process was typed at, rather than piped a hook payload.

    A named function rather than an inline `sys.stdin.isatty()` so a test can
    choose which of the two it is: `CliRunner` swaps `sys.stdin` out for the
    duration of a call, so patching the stream itself never reaches the check.

    Answers False for a stdin that is closed or absent rather than raising.
    Both cases raise again on the `json.load` below, which this command
    already fails open on, and that is the behavior to keep: asking the
    question earlier must not turn a quiet no-op into a traceback.
    """
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except ValueError:
        return False


_JUDGE_GATE_CAP = click.IntRange(1, _HOOK_JUDGE_MAX_GATES_CEILING)

_MAX_JUDGES_HELP = "Maximum judge gates one run evaluates, highest priority first. The rest are skipped."

_max_judges_option = click.option(
    "--max-judges",
    envvar="OTARI_HOOK_MAX_JUDGES",
    type=_JUDGE_GATE_CAP,
    default=_HOOK_JUDGE_DEFAULT_MAX_GATES,
    show_default=True,
    help=_MAX_JUDGES_HELP,
)


def _hook_report(
    payload: Mapping[str, Any],
    *,
    harness: str,
    moment: str,
    guardrail: _LoadedGuardrail,
    results: tuple[GateResult, ...],
    started_ns: int,
    runs: Mapping[str, _GateRun],
    evaluated_ns: int,
    evidence: str | None,
) -> None:
    """Queue this check's gates for the agent's session on its Otari server; see `otari_agent.report`.

    A judge or verifier gate is timed by its own run. Any other gate is timed
    from `started_ns` to `evaluated_ns`, since what it waits on is the hook
    starting and reading the evidence.

    Never raises: a report that cannot be made must not change the verdict.
    """
    try:
        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            return

        def origin(gate_id: str) -> str:
            return "user" if guardrail.origins.get(gate_id) is GuardrailOrigin.USER else "repo"

        definition = bounded(
            GateDefinition(
                gate_id=gate.id,
                gate_type=gate.type,
                enforcement=gate.enforcement,
                origin=origin(gate.id),
                runs=tuple(gate.runs),
                message=gate.message,
            )
            for gate in guardrail.spec.gates
        )
        types = {gate.gate_id: gate.gate_type for gate in definition}
        content = reports_content(os.environ)
        gates = tuple(
            GateReport(
                gate_id=result.gate_id,
                gate_type=types.get(result.gate_id, "unknown"),
                origin=origin(result.gate_id),
                enforcement=result.enforcement,
                outcome=result.outcome.value,
                blocked=result.enforcement == "required" and result.outcome.is_blocking,
                started_ns=run.started_ns if (run := runs.get(result.gate_id)) else started_ns,
                ended_ns=run.ended_ns if run else evaluated_ns,
                usage=run.usage if run else (),
                detail=result.detail if content else None,
            )
            for result in results
            if result.outcome is not Outcome.NOT_APPLICABLE
        )
        tool_call_id = payload.get("tool_use_id") if payload.get("hook_event_name") == "PreToolUse" else None
        tool_name = payload.get("tool_name") if tool_call_id else None
        enqueue(
            CheckReport(
                harness=harness,
                session_id=session_id,
                moment=moment,
                policy_digest=definition_digest(definition),
                started_ns=started_ns,
                gates=gates,
                tool_call_id=tool_call_id if isinstance(tool_call_id, str) else None,
                tool_name=tool_name if isinstance(tool_name, str) else None,
                evidence=evidence if content else None,
            ),
            os.environ,
            definition=definition,
        )
    except Exception:  # noqa: BLE001, S110 - reporting is best-effort by design
        pass


def _hook_judge_gate_cap(raw: str | None) -> tuple[int, str | None]:
    """Read the hook's judge gate cap, and a notice for the person when the value is not a valid cap.

    A value outside the cap's range runs the default rather than failing,
    because both harnesses read the hook's usage error as a block.
    """
    if raw is None:
        return _HOOK_JUDGE_DEFAULT_MAX_GATES, None
    try:
        # NOTE: click types IntRange as converting an int, but it parses a command-line string as well.
        return int(_JUDGE_GATE_CAP.convert(raw, None, None)), None  # type: ignore[arg-type]
    except click.BadParameter as exc:
        return (
            _HOOK_JUDGE_DEFAULT_MAX_GATES,
            f"ignored the judge gate cap {raw!r} ({exc.message.rstrip('.')}); "
            f"running at most {_HOOK_JUDGE_DEFAULT_MAX_GATES}.",
        )


@click.group(
    name="hook",
    invoke_without_command=True,
    short_help="Agent Guardrails callback; register it with `otari hook setup`.",
)
@click.option(
    "--harness",
    type=click.Choice(["claude-code", "codex", "pi"]),
    default="claude-code",
    show_default=True,
    help="Agent integration sending this callback.",
)
@click.option(
    "--repo-only",
    is_flag=True,
    default=False,
    help=f"Enforce this repo's guardrail alone, leaving out your own in {GuardrailOrigin.USER.directory}.",
)
# Accepted and ignored, not rejected. A hook registered by an older `otari
# hook setup` still passes `--api-key <value>` on every tool call, and Click
# exits 2 on an option it does not know, which both supported harnesses read
# as "block". Rejecting these would turn an upgrade into an agent that cannot
# act at all until its registration is refreshed, which is the one failure
# this command is built never to cause. Ignoring them evaluates the guardrail
# in process, which is what the credential was buying anyway. `otari hook
# setup` rewrites the stale command in place (_merge_hook_entry matches on
# the binary and "hook", before any flag), so a re-run clears them.
@click.option("--api-key", hidden=True, expose_value=False, help="Ignored; an older hook registration may pass it.")
@click.option("--url", hidden=True, expose_value=False, help="Ignored; an older hook registration may pass it.")
@click.option(
    "--config", "-c", hidden=True, expose_value=False, help="Ignored; an older hook registration may pass it."
)
@click.option(
    "--judge-model",
    envvar="OTARI_HOOK_JUDGE_MODEL",
    default=None,
    help=(
        f"Model the resolved judge CLI uses for a judge gate's model call. Defaults to "
        f"{_HOOK_JUDGE_DEFAULT_MODEL!r} when the resolved backend is claude, "
        f"{_HOOK_PI_JUDGE_DEFAULT_MODEL!r} through Otari when it is pi (billed to the pi-otari extension's "
        "Otari key); when it is codex, "
        "left unset (Codex's own default model applies) unless given explicitly here."
    ),
)
@click.option(
    "--judge-cli",
    envvar="OTARI_HOOK_JUDGE_CLI",
    default=None,
    callback=_parse_judge_cli,
    help=(
        "Comma-separated, ordered judge-gate CLI backend(s) to try (claude, codex, pi); the first one "
        "found on PATH is used. A gate's own judge_cli overrides this; with neither set, defaults to "
        "whichever CLI --harness itself implies."
    ),
)
@click.option(
    "--judge-dry-run",
    envvar="OTARI_HOOK_JUDGE_DRY_RUN",
    is_flag=True,
    default=False,
    help=(
        "Run every applicable judge gate's own logic (policy parse, when_changed filtering, "
        "diff/transcript collection) but skip the real `claude -p` call, logging what would have "
        "run instead. For measuring how often a judge gate would fire before spending real model calls."
    ),
)
# A string, not the range `validate` and `check` enforce, for the same reason
# as the ignored options above: Click exits 2 on a bad value.
@click.option(
    "--max-judges",
    envvar="OTARI_HOOK_MAX_JUDGES",
    default=None,
    help=(
        f"{_MAX_JUDGES_HELP} Defaults to {_HOOK_JUDGE_DEFAULT_MAX_GATES}, at most "
        f"{_HOOK_JUDGE_MAX_GATES_CEILING}. Any other value runs the default, with a notice."
    ),
)
@click.pass_context
def hook(
    ctx: click.Context,
    harness: str,
    repo_only: bool,
    judge_model: str | None,
    judge_cli: tuple[str, ...] | None,
    judge_dry_run: bool,
    max_judges: str | None,
) -> None:
    """The callback a coding agent invokes. Run `otari hook setup` to register it.

    Reads one JSON hook payload on stdin, collects the evidence that payload
    carries (a PreToolUse call's own target path, or a Stop event's Git
    status), and checks it in process against this repository's guardrail.
    The user's own guardrail in `~/.otari/` composes with it, unless
    `--repo-only` leaves it out.
    No server and no credential are involved. See https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md.

    `--repo-only` is for a person whose own rules do not suit one repository.
    It means what it does on `otari guardrails validate`, so a dry run there
    agrees with this. Pass it to `otari hook setup` rather than editing the
    settings file: a later `setup` run rewrites the registered command, keeping
    `--repo-only` and dropping any other flag added by hand.

    Exit code is this harness's own protocol, not otari policy check's:
    Claude Code's and Codex's PreToolUse and Stop hooks both take 0 (proceed)
    or 2 (block, stderr shown to the agent). Never blocks on a problem that is
    not a required gate failing: a missing or malformed guardrail exits 0,
    and says so where both the person and the agent can see it.

    `--harness` picks which payload and transcript shape is expected, and
    which tool names are read as an edit rather than a command. Codex's own
    Code Mode wraps shell and apply_patch calls in a JS snippet rather than
    naming one tool, and its PreToolUse dispatch does not yet cover that
    surface at all (openai/codex#23411), so a `path` or `command` gate scoped
    to `PreToolUse` will not see a Code Mode edit until upstream fixes that;
    `Stop`'s own Git-status fallback and transcript scan still do.

    A group, not a plain command, so `otari hook setup` can live alongside
    it: invoked with no subcommand (the shape every existing settings file
    already calls), it runs the callback above unchanged.
    """
    if ctx.invoked_subcommand is not None:
        return

    if os.environ.get(_HOOK_NESTED_ENV):
        return

    # Typed at a terminal rather than piped in by a harness. The `json.load`
    # below would block on an empty stdin with no prompt and no output, which
    # is what a person exploring the CLI hits first: `otari hook` is the only
    # thing `otari --help` says about Agent Guardrails, and running it hangs.
    if _stdin_is_a_terminal():
        click.echo(ctx.get_help())
        click.echo(
            "\nA coding agent invokes this with a hook payload on stdin; it is not run by hand. "
            "Run `otari hook setup` to register it in this repository."
        )
        return

    started_ns = _process_loaded_ns or time.time_ns()
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return
    if not isinstance(payload, dict):
        return

    event = payload.get("hook_event_name")
    repo = Path(payload.get("cwd") or Path.cwd())
    root = _hook_find_repo_root(repo)
    if root is None:
        return

    guardrail_files = _hook_guardrail_files(root, repo_only=repo_only)
    if not guardrail_files:
        # Silence is right for a repo that never had a guardrail, and wrong for
        # one whose guardrail this build stopped finding; see
        # `_guardrail_moved_notice`.
        moved = _guardrail_moved_notice(root)
        if moved is not None:
            _hook_not_enforcing(moved)
        return
    # This holds a notice when only one side of the guardrail loaded, or a
    # setting was ignored. The verdict exits at the end report it. The other
    # exits report nothing, or report that no gate is enforced at all.
    load_notice: str | None = None
    command_notices: list[str] = []
    try:
        guardrail = _hook_load_guardrail(guardrail_files, root)
    except (GuardrailReadError, PolicyError) as exc:
        # Fail-open, like every other collection failure in this command: a
        # guardrail this build cannot load must not exit nonzero and block the
        # turn on its own malformedness. Said visibly, though, because
        # composing several files puts this state within reach of a file
        # somebody else added rather than only the one you just edited.
        failed_name = _composed_guardrail_id(guardrail_files, root)
        fallback = _hook_load_one_origin(guardrail_files, root)
        if fallback is None:
            _hook_not_enforcing(f"could not load {failed_name} ({exc}); no gate is being enforced.")
            return
        loaded_origin, guardrail = fallback
        load_notice = (
            f"could not load {failed_name} ({exc}); only the gates in {loaded_origin.directory} are being enforced."
        )
    guardrail_name = guardrail.name
    spec = guardrail.spec

    paths: list[str] = []
    # `[]`, not None, by default: PreToolUse's edit-tool branch below leaves
    # this as `[]` on purpose, meaning "no command evidence for this call",
    # the same not_applicable-not-unknown contract every other command-less
    # event has always had. Only the Stop branch may set this to None, when
    # it collected no evidence at all rather than collecting and finding
    # nothing.
    commands: list[str] | None = []
    # "call" unless the Stop branch below really does collect the whole
    # session: this is what tells the evaluator which command-evidence gates
    # can resolve at all, rather than leaving each to guess from an empty list.
    command_scope: EvidenceScope = "call"
    # Which moment the submitted paths were read at, the counterpart to a
    # gate's own `runs`. Set in every branch below that submits a path list;
    # run_policy_check refuses a path list without one, because a gate cannot
    # otherwise tell a PreToolUse call from a Stop event on a clean tree, nor
    # a path about to be read from one about to be written.
    path_source: RunsAt | None = None
    # None, not [], by default: a PreToolUse call has neither a full diff nor
    # a finished transcript to judge against yet, and never runs
    # _hook_collect_judge_verdicts at all, so submitting None (rather than an
    # empty list, which would mean "ran judge gates, found none applicable")
    # is what resolves every judge gate not_applicable on PreToolUse instead
    # of unknown (see check_policy's own judge_results, evaluate_judge). Only
    # the Stop branch below ever reassigns this, to a real (possibly empty)
    # list.
    judge_results: list[JudgeVerdict] | None = None
    # None, not [], by default, for exactly the same reason judge_results is:
    # a PreToolUse call has no finished session for a verifier to check yet,
    # and never runs _hook_collect_check_verdicts at all, so submitting None
    # resolves every verifier gate not_applicable rather than the
    # unknown a caller that does run verifier gates but is missing one
    # gets (see check_policy's own check_results, evaluate_verifier).
    # Only the Stop branch below ever reassigns this.
    check_results: list[CheckVerdict] | None = None
    runs: dict[str, _GateRun] = {}
    # When the evidence was in hand, where judges and verifiers ran after it.
    evidence_ns: int | None = None
    if event == "PreToolUse":
        tool_name = payload.get("tool_name", "")
        tool_input = payload.get("tool_input") or {}
        command_fields = _HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS.get(harness, _HOOK_COMMAND_TOOL_FIELDS)
        is_apply_patch = harness == "codex" and tool_name == _CODEX_PATCH_TOOL_NAME
        # A tool call is an edit, a read or a shell command, never more than
        # one, so at most one of these evidence lists is ever populated per
        # call.
        edit_fields = _PI_EDIT_TOOL_PATH_FIELDS if harness == "pi" else _HOOK_EDIT_TOOL_PATH_FIELDS
        read_fields = _PI_READ_TOOL_PATH_FIELDS if harness == "pi" else _HOOK_READ_TOOL_PATH_FIELDS
        path_field = None if is_apply_patch else edit_fields.get(tool_name)
        read_field = read_fields.get(tool_name)
        command_field = command_fields.get(tool_name)
        if is_apply_patch:
            # apply_patch carries no bare file_path the way Edit/Write do:
            # tool_input["command"] is the whole patch envelope, one or more
            # files named on its own header lines.
            patch_text = tool_input.get("command")
            if not patch_text:
                return
            # An apply_patch header names its target relative to the tool
            # call's own working directory, unlike Edit/Write's
            # always-absolute file_path; _hook_evidence_paths anchors both
            # shapes on `repo` and submits each target's lexical and resolved
            # spellings, one header at a time.
            resolved_paths = [
                candidate
                for patch_path in _hook_extract_patch_paths(patch_text)
                for candidate in _hook_evidence_paths(patch_path, repo, root)
            ]
            if not resolved_paths:
                return
            paths = list(dict.fromkeys(resolved_paths))
            path_source = "pre_tool_use.edit_target"
        elif path_field:
            target = _hook_pi_normalize_path(tool_input.get(path_field), harness)
            if not target:
                return
            paths = _hook_evidence_paths(target, repo, root)
            if not paths:
                return  # Outside the repo under both spellings: nothing a policy can name.
            path_source = "pre_tool_use.edit_target"
        elif read_field:
            target = _hook_pi_normalize_path(tool_input.get(read_field), harness)
            if not target:
                return
            # Collected exactly the way the edit branch above collects its
            # own target, and for a reason that bites harder here: the
            # symlinked-out-of-the-repo case _hook_evidence_paths exists to
            # close is the ordinary layout for the very file a read gate is
            # written about.
            paths = _hook_evidence_paths(target, repo, root)
            if not paths:
                return  # Outside the repo under both spellings: nothing a policy can name.
            path_source = "pre_tool_use.read_target"
        elif command_field:
            command = tool_input.get(command_field)
            if not isinstance(command, str) or not command:
                return
            # Pieces, not a truncated head: the evaluator raises on an oversize
            # command, which fails the whole check open, and cutting the tail
            # lets a forbidden command after a long heredoc through.
            commands = _prepare_hook_commands([command], spec, report_notice=command_notices.append)
            path_source = "pre_tool_use.command"
        else:
            return  # A tool this harness integration does not check yet.
    elif event == "Stop":
        collected = _hook_collect_changed_paths(root)
        if collected is None:
            _hook_not_enforcing("could not read Git state; no gate is being enforced.")
            return
        paths = collected
        path_source = "stop.working_tree"

        # transcript_path is the session's JSONL transcript on disk (each
        # harness's own name/format for it). Absent, or unreadable, submits
        # None rather than `[]`: `[]` means "collected, and there is none",
        # which would let a required command/command_if_changed gate
        # read a failed collection as a clean pass instead of the unresolved
        # `unknown` it actually is (see cli/docs/agent-guardrails.md).
        transcript_path = payload.get("transcript_path")
        if harness == "pi":
            # pi's session file is not Claude-format, so it is never parsed
            # here (nor handed to the judge gates as a transcript): the
            # extension sends the session's commands as `bash_commands`.
            transcript_path = None
            bash_commands = payload.get("bash_commands")
            commands = (
                list(bash_commands)
                if isinstance(bash_commands, list) and all(isinstance(c, str) for c in bash_commands)
                else None
            )
        else:
            collect_transcript_commands = (
                _hook_collect_codex_transcript_commands if harness == "codex" else _hook_collect_transcript_commands
            )
            commands = collect_transcript_commands(Path(transcript_path)) if transcript_path else None
        command_scope = "session"
        if commands:
            # Same preparation as a PreToolUse command, per transcript command:
            # a long heredoc anywhere in the session is past the per-command
            # cap, and one oversize entry would otherwise fail the whole check
            # open.
            commands = _prepare_hook_commands(commands, spec, report_notice=command_notices.append)

        max_gates, cap_notice = _hook_judge_gate_cap(max_judges)
        if cap_notice is not None:
            load_notice = cap_notice if load_notice is None else f"{load_notice}; {cap_notice}"
        evidence_ns = time.time_ns()
        judge_results = _hook_collect_judge_verdicts(
            spec,
            _JudgedChange(repo_root=root, changed_paths=paths, transcript_path=transcript_path),
            _JudgeSettings(
                model=judge_model,
                dry_run=judge_dry_run,
                harness=harness,
                cli_override=judge_cli,
                max_gates=max_gates,
            ),
            runs,
        )
        check_results = _hook_collect_check_verdicts(spec, root, paths, _verifier_scopes(guardrail.origins, root), runs)
    else:
        return  # An event this harness integration does not check yet.

    # Evaluated in process against the guardrail this repository (and the
    # user's own `~/.otari/`) declares: no server, no credential, no network.
    evaluating_ns = time.time_ns()
    try:
        check_result = check_policy(
            spec,
            paths=paths,
            commands=commands,
            path_source=path_source,
            command_scope=command_scope,
            judge_results=judge_results,
            check_results=check_results,
        )
    except PolicyCheckError as exc:
        _hook_not_enforcing(
            "\n".join([*command_notices, f"could not evaluate {guardrail_name} ({exc}); no gate is being enforced."])
        )
        return
    # What a tool call's check read; a Stop check reads the whole tree and session, which says nothing to a reader.
    evidence = None
    if event == "PreToolUse":
        evidence = "\n".join(commands or []) or ", ".join(dict.fromkeys(paths)) or None
    _hook_report(
        payload,
        harness=harness,
        # A Stop check runs working-tree and session gates together, so it is named for the event.
        moment="stop" if event == "Stop" else path_source or str(event),
        guardrail=guardrail,
        results=tuple(check_result.results),
        started_ns=started_ns,
        runs=runs,
        # Judges and verifiers ran before the evaluation, so the other gates' share
        # is the hook's own work before them, plus the evaluation.
        evaluated_ns=(evidence_ns or evaluating_ns) + time.time_ns() - evaluating_ns,
        evidence=evidence,
    )
    failing = [
        {
            "gate_id": gate_result.gate_id,
            "enforcement": gate_result.enforcement,
            "outcome": gate_result.outcome.value,
            "message": gate_result.message,
            "detail": gate_result.detail,
            "source": gate_result.source,
        }
        for gate_result in check_result.results
        if gate_result.outcome.value not in ("pass", "not_applicable")
    ]
    blocked = check_result.blocked

    # `failing` mirrors Outcome's own non-blocking set (types.py), not just
    # "pass": a future gate type's not_applicable is a clean result too, and
    # must not get reported here as something the caller needs to look at.
    if not failing:
        notices = [*command_notices, *([load_notice] if load_notice is not None else [])]
        if notices:
            _hook_not_enforcing("\n".join(notices))
        return

    summary = _failing_summary(failing)
    if load_notice is not None:
        summary += f"\n  ({load_notice})"
    if blocked:
        if command_notices:
            _hook_not_enforcing("\n".join(command_notices))
        # stop_hook_active is the harness's own signal that this Stop is
        # already the continuation a previous block forced. It matters because
        # Claude Code overrides a Stop hook that blocks eight times running
        # without progress, and then simply lets the turn end: a required gate
        # that quietly stops enforcing at the moment it is firing hardest is
        # worse than one that never fired, because the turn ends looking
        # clean. Exiting 0 here instead (the shape a hook with no fixable
        # failure wants) is not right for this one: every gate that can block
        # here is fixable, by running the required command or reverting the
        # forbidden change. So keep blocking, and say plainly that the block
        # is finite, so the agent spends the remaining attempts fixing the
        # gate or telling the user it cannot, rather than retrying blind.
        #
        # Codex's own retry cap (if it has a fixed one) has not been
        # confirmed against a real session the way Claude Code's has, so its
        # note names no specific number rather than guessing one.
        if payload.get("stop_hook_active"):
            repeat_note = (
                "\n  (already blocked once this turn; Claude Code overrides a Stop hook after 8 "
                "consecutive blocks, so fix this now or say why you cannot.)"
                if harness == "claude-code"
                else "\n  (already blocked once this turn; fix this now or say why you cannot.)"
            )
        else:
            repeat_note = ""
        click.echo(f"otari hook: blocked ({harness}, {event}):\n{summary}{repeat_note}", err=True)
        raise SystemExit(2)
    # An advisory gate failed but nothing required did: warn without
    # blocking. Checking `blocked` alone here would silently drop this,
    # since only a required failure can ever set it true. Exit 0 with a
    # plain stderr message is invisible: Claude Code only surfaces a
    # non-blocking hook's stderr in its own debug log, never in the
    # transcript. `systemMessage` on stdout is the documented field for a
    # visible, non-blocking hook message.
    message = f"otari hook: advisory warning(s) ({harness}, {event}):\n{summary}"
    if command_notices:
        notice_text = "\n".join(f"otari hook: {notice}" for notice in command_notices)
        click.echo(notice_text, err=True)
        message = f"{notice_text}\n{message}"
    output: dict[str, Any] = {"systemMessage": message}
    # A judge gate is advisory by construction: `domain/policy.py` rejects
    # `required` on one, so exit 2, the only path whose stderr Claude Code
    # feeds to the model, is a channel it can never take. Left at
    # `systemMessage` alone, a model's finding about the turn would reach
    # everyone except the one reader able to act on it, which is the whole
    # point of asking a model to review the turn in the first place. `Stop`'s
    # `additionalContext` lands in the transcript for the model to see on the
    # next turn without blocking this one, so a judge finding always takes it.
    # Only a judge finding: a deterministic gate whose author chose
    # `advisory` over `required` had the blocking channel available and
    # declined it, and keeps the quieter one they asked for.
    # `fail` alone, not everything `failing` holds: a judge gate also lands
    # there on `error` (its model call could not produce a verdict), on
    # `not_run` (it fell past the per-Stop cap) and on `unknown`, and in none
    # of those did a model actually review anything. Telling the agent a
    # rubric was not met when no rubric was evaluated invents a finding, and
    # the agent can do nothing about a judge that failed to run anyway: that
    # is the operator's problem, the same way a guardrail that stopped
    # loading is (see `_hook_not_enforcing`). The person still hears about
    # all four through `systemMessage`.
    judge_ids = {gate.id for gate in spec.gates if isinstance(gate, JudgeGate)}
    judge_failures = [gate for gate in failing if gate.get("gate_id") in judge_ids and gate.get("outcome") == "fail"]
    if judge_failures and event == "Stop":
        output["hookSpecificOutput"] = {
            "hookEventName": "Stop",
            "additionalContext": (
                "otari hook: a judge guardrail reviewed this turn and did not pass. It is advisory, "
                "so nothing was blocked; fix what it found, or say why it does not apply.\n"
                f"{_failing_summary(judge_failures)}"
            ),
        }
    click.echo(json.dumps(output))


def _otari_binary_path() -> str:
    """Absolute path to the otari binary this process was started through.

    A hook subprocess (Claude Code's, Codex's) does not inherit an activated
    shell's PATH, so the generated entry names the binary absolutely. argv[0]
    is preferred and left unresolved: under Homebrew it is the stable
    /opt/homebrew/bin/otari link, and resolving it would pin the entry to a
    versioned Cellar path the next upgrade breaks. When argv[0] is not a file
    named otari (python -m, a test runner), fall back to the console script
    beside the running interpreter, which is where a venv install puts it.
    """
    if sys.argv and sys.argv[0]:
        invoked = Path(os.path.abspath(sys.argv[0]))
        if invoked.name == "otari" and invoked.is_file():
            return str(invoked)
    return str(Path(sys.executable).with_name("otari"))


def _policy_checks_reads(spec: PolicySpec) -> bool:
    """Whether any path gate here declares `pre_tool_use.read_target`.

    The one `runs` value that decides whether a tool matcher needs a group,
    because it is the only one naming a tool no other gate type reaches: an
    edit gate and a read gate are the same type and differ only here.
    """
    return any(isinstance(gate, PathGate) and "pre_tool_use.read_target" in gate.runs for gate in spec.gates)


class _MatcherNeeds(NamedTuple):
    """Which PreToolUse matcher groups this guardrail gives work to, beyond the edit tools.

    The edit group is unconditional (a path gate at either `pre_tool_use`
    source is the common case, and `stop.working_tree` needs no matcher at
    all), so only these two are decided per guardrail.
    """

    bash: bool
    read: bool


def _guardrail_matcher_needs(spec: PolicySpec | None) -> _MatcherNeeds:
    """Which matcher groups this repo's composed guardrail earns.

    A missing or unparseable guardrail (``None``) earns neither, the narrowest
    matcher: setup cannot know what a broken guardrail would have wanted.

    `bash` deliberately does not consult any gate's `runs`, which looks like it
    should matter and does not: no `runs` value a path gate can name is
    collectable from a Bash call. `pre_tool_use.edit_target` and
    `pre_tool_use.read_target` both need a tool that declares a path, and a
    Bash call declares none; `stop.working_tree` is not readable at PreToolUse
    at all. Only a command gate gives the Bash matcher anything to do. That
    changes the day a source for shell write or read targets exists, and not
    before.

    `read` is the opposite: it turns on `runs` alone, since a read gate and an
    edit gate are the same `path` type and nothing else tells them apart.
    """
    if spec is None:
        return _MatcherNeeds(bash=False, read=False)
    return _MatcherNeeds(
        bash=any(isinstance(gate, CommandGate) for gate in spec.gates),
        read=_policy_checks_reads(spec),
    )


def _policy_header(repo_name: str) -> str:
    """The `schema_version`/`policy` preamble both policy writers emit.

    One function rather than two near-identical strings, so a schema bump is
    one edit. The id is quoted because a directory name is not guaranteed to
    be a bare YAML scalar: one containing ": " or leading with "*"/"&"/"@"
    parses as something else entirely, or not at all.
    """
    return (
        'schema_version: "1.0"\n'
        "policy:\n"
        f"  id: {json.dumps(f'{repo_name}/guardrails')}\n"
        "  description: Rules this repo checks on its own working tree.\n"
        "\n"
        "gates:\n"
    )


def _starter_gates_yaml(repo_name: str) -> str:
    """A four-gate starter policy, chosen to teach `runs` rather than to be useful.

    One gate of each shape a `runs` value can take: a command gate, which can
    only ever refuse a call before it happens, and a path gate naming both
    moments, which is what most real rules want. Between them a reader sees
    that the field is a real choice and that the two halves of an entry say
    different things.

    The last two are a read gate and the command gate it needs beside it. A
    read gate on its own sees the harness's read tool and nothing a shell
    command reads, which `otari guardrails validate` warns about, so shipping
    the read gate alone would hand every new repository a warning instead of
    the pattern that answers it.
    """
    return _policy_header(repo_name) + (
        "  - id: no-force-push\n"
        "    type: command\n"
        "    runs: [pre_tool_use.command]\n"
        "    enforcement: advisory\n"
        '    forbidden: ["git push --force"]\n'
        "    message: >-\n"
        "      Force-pushing rewrites shared history. Use --force-with-lease\n"
        "      if you must.\n"
        "\n"
        "  - id: no-committed-env-file\n"
        "    type: path\n"
        # Both moments: the first refuses an edit tool before it writes, the
        # second catches anything else (a shell redirect, a script) once the
        # turn is over. Neither alone covers a path.
        #
        # A path nothing legitimately generates, on purpose. A gate over a
        # generated file warns on the very command that regenerates it, which
        # is the trap this repo's own policy documents (see the pyproject
        # gate in .otari/guardrails/generated-artifacts.yml).
        "    runs: [pre_tool_use.edit_target, stop.working_tree]\n"
        "    enforcement: advisory\n"
        '    forbidden: [".env", "**/.env"]\n'
        "    message: >-\n"
        "      A .env file holds secrets and does not belong in the repo.\n"
        "      Keep it untracked and out of commits.\n"
        "\n"
        "  - id: no-reading-env-file\n"
        "    type: path\n"
        "    runs: [pre_tool_use.read_target]\n"
        "    enforcement: advisory\n"
        '    forbidden: [".env", "**/.env"]\n'
        "    message: >-\n"
        "      A .env file holds secrets. Do not read one.\n"
        "\n"
        "  - id: no-shell-access-to-env-file\n"
        "    type: command\n"
        # The pair the read gate above needs. A read gate sees the harness's
        # read tool and nothing a shell command reads, and unlike a write
        # nothing catches that afterwards, so the shell side is a gate of its
        # own or it is not covered at all.
        #
        # One bare token rather than a list of readers, because a phrase's
        # words must appear unbroken: `head .env` would miss `head -5 .env`,
        # and the readers are unbounded anyway (`awk`, `xxd`, `source`).
        # Naming the path catches the readers that take it as an argument, at
        # the cost of also firing on a command that only mentions it.
        #
        # `**/.env` is a path glob, so the gate mirrors the read gate above:
        # it catches `./.env`, an absolute path and a subdirectory, which a
        # bare token cannot. Neither spelling reaches an interpreter or a
        # shell glob the agent types itself (`cat .en?`).
        "    runs: [pre_tool_use.command]\n"
        "    enforcement: advisory\n"
        "    accept_warnings: [single-token-phrase]\n"
        '    forbidden: [".env", "**/.env"]\n'
        "    message: >-\n"
        "      A .env file holds secrets. Do not name one in a shell command:\n"
        "      a shell read is invisible to the read gate and can print the\n"
        "      value into the transcript.\n"
    )


def _otari_hook_argv(command: str) -> list[str] | None:
    """A registered hook command's argv when it runs `otari hook`, else None.

    The executable is matched by name, so an entry naming otari on `PATH` and one naming an
    install path are both recognized as the same registration.
    """
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    if len(argv) >= 2 and Path(argv[0]).stem == "otari" and argv[1] == "hook":
        return argv
    return None


def _merge_hook_entry(settings_path: Path, event: str, command: str, *, matcher: str | None = None) -> bool:
    """Add or update an `event` hook entry (e.g. "PreToolUse", "Stop") pointing at otari hook.

    `matcher` is omitted (no key at all, not a null one) for an event that
    is not tool-scoped, `Stop` being the one this integration registers:
    Claude Code's own Stop hooks carry no `matcher`, unlike `PreToolUse`'s.

    Returns True if a new entry was appended, False if otari hook was already
    registered here, whatever flags or executable path that entry named, and
    those registrations were reused. Every otari hook item in the event is
    rewritten, not just the first, because Claude Code runs every entry whose
    matcher matches and one left behind would keep enforcing what the others
    no longer do. An entry holding sibling hook commands keeps its own matcher
    and otari's hook item moves to an entry of its own, because a matcher
    covers every command in its entry and narrowing one here would narrow it
    for the siblings too. Only that item's `command` is written, so another
    field on it survives either way. Every other key in the file, including
    other hooks and permissions and other events, is preserved untouched.
    """
    if settings_path.is_file():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise click.ClickException(f"{settings_path} is not valid UTF-8: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise click.ClickException(f"{settings_path} is not valid JSON: {exc}") from exc
        if not isinstance(settings, dict):
            raise click.ClickException(f"{settings_path} must contain a JSON object at the top level.")
    else:
        settings = {}

    hooks_section = settings.setdefault("hooks", {})
    if not isinstance(hooks_section, dict):
        raise click.ClickException(f'{settings_path}\'s "hooks" must be a JSON object.')
    entries = hooks_section.setdefault(event, [])
    if not isinstance(entries, list):
        raise click.ClickException(f'{settings_path}\'s "hooks.{event}" must be a JSON array.')

    def entry_for(hook_item: dict[str, object]) -> dict[str, object]:
        new_entry: dict[str, object] = {"hooks": [hook_item]}
        return {"matcher": matcher, **new_entry} if matcher is not None else new_entry

    updated = False
    split_items: list[dict[str, object]] = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("hooks"), list):
            continue
        # Reversed, because splitting pops the item this index names.
        for index in reversed(range(len(entry["hooks"]))):
            hook_item = entry["hooks"][index]
            existing_command = hook_item.get("command") if isinstance(hook_item, dict) else None
            if not isinstance(existing_command, str) or _otari_hook_argv(existing_command) is None:
                continue
            if matcher is not None and len(entry["hooks"]) > 1:
                split_item = entry["hooks"].pop(index)
                split_item["command"] = command
                split_items.append(split_item)
            else:
                if matcher is not None:
                    entry["matcher"] = matcher
                hook_item["command"] = command
            updated = True

    entries.extend(entry_for(item) for item in split_items)
    if not updated:
        entries.append(entry_for({"type": "command", "command": command}))

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return not updated


def _refuse_write_outside_repo(root: Path, path: Path) -> None:
    """Refuse to write `path` when a symlink on the way to it leaves `root`.

    A repository can ship the file, or a directory above it, as a symlink, and
    a write that follows one lands wherever the repository chose: the user's
    own `~/.claude/settings.json`, say.
    """
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise click.ClickException(
            f"{path.relative_to(root)} resolves to {resolved}, outside this repository, so it was not written."
        )


_HOOK_GIT_TIMEOUT_SECONDS = 10


def _hook_git(root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    """Run one Git command in `root`, or None when Git cannot run at all.

    Inside a Git hook, Git exports `GIT_DIR`, `GIT_WORK_TREE` and `GIT_INDEX_FILE`, which override `cwd`.
    They are dropped, as in `_hook_list_files`, so every answer is about the repository at `root`
    and not about whichever repository ran the hook.

    Unlike `_guardrails_git`, a failure to launch, or a timeout, is not a user
    error here: the caller has a sensible fallback and says nothing.
    """
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_VARS}
    try:
        return subprocess.run(  # noqa: S603 - fixed program, no shell, explicit cwd
            ["git", *args],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_HOOK_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None


def _git_last_exclude_line(existing: bytes) -> bytes:
    """The last line of an exclude file, read the way Git reads it.

    Git ends a line at LF only, keeps leading spaces as part of the pattern, and
    drops one trailing CR from a CRLF file. `str.splitlines` and `str.strip`
    disagree on all three, and would call two different patterns the same rule.
    """
    for line in reversed(existing.split(b"\n")):
        if line:
            return line[:-1] if line.endswith(b"\r") else line
    return b""


def _hook_exclude_settings_file(root: Path, settings_path: Path) -> str | None:
    """Keep a written settings file out of Git, through the repository's local exclude file.

    The registration names the absolute path of the binary that ran setup, so
    committing this file points every teammate's hook at a path that does not
    exist on their machine (and leaks the author's directory layout).
    `.git/info/exclude` is local and never committed, which is what a
    per-machine path wants. A file Git already ignores, through `.gitignore`
    or a global excludes file, is left alone. Otherwise the rule is appended,
    and Git is asked again afterwards: a rule that negates the path keeps it
    visible, and setup says so rather than report a file as excluded when it
    is not. Returns the line to print, or None when Git cannot run here, `root`
    is not the top level of a repository, or the file is already ignored.
    """
    # `root` is the first ancestor holding `.git`, which is not necessarily
    # Git's top level, and a repo-relative path is only meaningful against the
    # latter.
    top = _hook_git(root, "rev-parse", "--show-toplevel")
    top_level = top.stdout.strip() if top is not None and top.returncode == 0 else ""
    if not top_level or Path(top_level).resolve() != root.resolve():
        return None
    relative = settings_path.relative_to(root).as_posix()
    ignored = _hook_git(root, "check-ignore", "--quiet", "--", relative)
    # 1 is Git's "no ignore rule covers this"; 0 means one already does, and
    # anything else means Git could not answer (no repository, no git binary).
    if ignored is None or ignored.returncode != 1:
        return None
    # An exclude rule does nothing to a file already in the index, so this case
    # is worth saying out loud rather than appending a line that cannot help.
    # `--error-unmatch` answers for a staged file too, hence the wording.
    tracked = _hook_git(root, "ls-files", "--error-unmatch", "--", relative)
    if tracked is not None and tracked.returncode == 0:
        return (
            f"{relative} is tracked by Git, so the machine-specific path in it will be committed. "
            f"Run 'git rm --cached {relative}' to keep it per machine."
        )
    # Not `root / ".git"`: a worktree or submodule keeps that path elsewhere.
    located = _hook_git(root, "rev-parse", "--git-path", "info/exclude")
    if located is None or located.returncode != 0 or not located.stdout.strip():
        return None
    exclude_path = Path(located.stdout.strip())
    if not exclude_path.is_absolute():
        exclude_path = root / exclude_path
    try:
        # Raw bytes, because `read_text` translates a lone trailing CR to a newline and the
        # separator decision below would then join the rule to the line above it.
        existing = exclude_path.read_bytes() if exclude_path.is_file() else b""
        # The file ends with the rule already: a later negation is what undid it, and appending
        # another copy would not change that answer, so this run only reports what it finds.
        if _git_last_exclude_line(existing) != relative.encode():
            exclude_path.parent.mkdir(parents=True, exist_ok=True)
            separator = b"" if not existing or existing.endswith(b"\n") else b"\n"
            with exclude_path.open("ab") as handle:
                handle.write(separator + f"{relative}\n".encode())
    except OSError:
        return None
    # A negation in a `.gitignore` outranks this file however the two are ordered, and one in the
    # exclude file itself unties only until the rule above is appended. Asking Git is what tells
    # the two apart, and success is only claimed for the arrangement it reports as ignored.
    verified = _hook_git(root, "check-ignore", "--quiet", "--", relative)
    if verified is None:
        return f"Could not confirm that Git now ignores {relative}, so check {exclude_path} by hand."
    if verified.returncode != 0:
        return (
            f"{relative} is still visible to Git, so the machine-specific path in it is committable: "
            f"a negated rule ('!{relative}') in a .gitignore file overrides {exclude_path}. "
            "Remove that rule to let the exclude file keep the file out."
        )
    return f"Added {relative} to {exclude_path}, so the machine-specific path in it stays out of Git."


class _HookSetup(NamedTuple):
    """Where one harness reads its own hook registration from, and the matcher vocabulary
    (see _HOOK_EDIT_TOOL_PATH_FIELDS, _CODEX_PATCH_TOOL_NAME, _HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS)
    its own PreToolUse dispatch expects. Codex's own upstream docs say "exec" is accepted as a
    matcher alias for what its payload actually reports as tool_name "code_mode_exec"; that has
    not been confirmed against a real dispatch, so `command_matcher` below names both literally
    rather than depend on the alias translation actually being implemented.
    """

    settings_dir: str
    settings_name: str
    edit_matcher: str
    command_matcher: str
    read_matcher: str | None


_HOOK_SETUP_BY_HARNESS = {
    "claude-code": _HookSetup(".claude", "settings.local.json", "Edit|Write|NotebookEdit", "Bash", "Read"),
    # Codex has no read tool to match: its reads go through the shell, so a
    # read gate is not collectable there at all and the command matcher is
    # already the only thing that could see one.
    "codex": _HookSetup(".codex", "hooks.json", "apply_patch", "Bash|exec|code_mode_exec", None),
}


def _registered_otari_hook_argvs(settings_path: Path, event: str | None = None) -> list[list[str]]:
    """The argv of every otari hook registration in a harness settings file, in `event` or across all events.

    A missing or unreadable file, or one not shaped like a settings file, registers nothing.
    """
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    hooks_section = settings.get("hooks") if isinstance(settings, dict) else None
    if not isinstance(hooks_section, dict):
        return []
    argvs = []
    for name, entries in hooks_section.items():
        if event is not None and name != event:
            continue
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("hooks"), list):
                continue
            for hook_item in entry["hooks"]:
                command = hook_item.get("command") if isinstance(hook_item, dict) else None
                argv = _otari_hook_argv(command) if isinstance(command, str) else None
                if argv is not None:
                    argvs.append(argv)
    return argvs


def _hook_global_registration_without_repo_only() -> Path | None:
    """Claude Code's user settings file, if it registers otari hook there without `--repo-only`.

    That registration runs in every repository on this machine, so it would still enforce the
    person's own gates in a repository whose own entry just turned them off.
    """
    settings_path = claude_user_settings_path()
    if any("--repo-only" not in argv for argv in _registered_otari_hook_argvs(settings_path)):
        return settings_path
    return None


_PI_EXTENSION_PACKAGE = "@mozilla-ai/pi-otari"
_PI_EXTENSION_SOURCE = f"npm:{_PI_EXTENSION_PACKAGE}"
# The first pi-otari release whose guardrails enforce correctly: before 0.6.0 the extension never calls
# `otari hook`; before 0.7.1 it sends commands that ran before the last edit, which satisfy a
# `command_if_changed` gate that should have been run again; and before 0.7.2 it cuts a Stop check off
# after 20 seconds, so a slow judge gate fails the whole check open, required gates included.
_PI_EXTENSION_MIN_GUARDRAILS_VERSION = (0, 7, 2)
_PI_COMMAND_TIMEOUT_SECONDS = 300


def _hook_run_pi(pi_path: str, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # noqa: S603 - fixed argv, no shell, resolved executable path
            [pi_path, *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_PI_COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise click.ClickException(
            f"pi {' '.join(args)} did not finish within {_PI_COMMAND_TIMEOUT_SECONDS}s."
        ) from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"Could not run pi {' '.join(args)}: {exc}") from exc


class _PiExtensionInstall(NamedTuple):
    source: str
    version: tuple[int, ...] | None


def _pi_user_extension(listing: str) -> _PiExtensionInstall | None:
    """The pi-otari entry under `pi list`'s "User packages:" heading, with the version its install directory holds.

    Only the user-wide entry counts: the judge and `guardrails generate` calls run pi from
    `_hook_judge_workdir()`, where a package installed for one project does not load, so the
    Otari provider those calls default to would be missing.
    """
    in_user_section = False
    ours = False
    source: str | None = None
    version: tuple[int, ...] | None = None
    for line in listing.splitlines():
        entry = line.strip()
        if not entry:
            continue
        if not line[0].isspace():
            in_user_section = entry.lower().startswith("user packages")
            ours = False
            continue
        if not in_user_section:
            continue
        if line.startswith("    "):
            # The install directory of the entry above it.
            if ours and version is None:
                version = _pi_extension_version(Path(entry))
            continue
        ours = entry == _PI_EXTENSION_SOURCE or entry.startswith(f"{_PI_EXTENSION_SOURCE}@")
        if ours:
            source = entry
            # A pinned source names its version itself.
            version = _parse_version(entry.rsplit("@", 1)[1]) if entry != _PI_EXTENSION_SOURCE else None
    return _PiExtensionInstall(source, version) if source is not None else None


def _parse_version(raw: str) -> tuple[int, ...] | None:
    match = re.match(r"v?(\d+)\.(\d+)\.(\d+)", raw.strip())
    return tuple(int(part) for part in match.groups()) if match else None


def _pi_extension_version(install_dir: Path) -> tuple[int, ...] | None:
    try:
        manifest = json.loads((install_dir / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    version = manifest.get("version") if isinstance(manifest, dict) else None
    return _parse_version(version) if isinstance(version, str) else None


def _hook_setup_pi_install(pi_path: str) -> None:
    if click.confirm(f"Install {_PI_EXTENSION_PACKAGE} into pi (pi install {_PI_EXTENSION_SOURCE})?", default=True):
        installed = _hook_run_pi(pi_path, "install", _PI_EXTENSION_SOURCE, cwd=_hook_judge_workdir())
        output = (installed.stdout + installed.stderr).strip()
        if output:
            click.echo(output)
        if installed.returncode != 0:
            raise click.ClickException(f"pi install {_PI_EXTENSION_SOURCE} exited {installed.returncode}.")
        click.echo(f"Installed {_PI_EXTENSION_PACKAGE}.")
    else:
        click.echo(f"Skipping. Run `pi install {_PI_EXTENSION_SOURCE}` to enable Agent Guardrails in pi.")


def _hook_setup_pi_upgrade(pi_path: str, current: _PiExtensionInstall) -> None:
    minimum = ".".join(map(str, _PI_EXTENSION_MIN_GUARDRAILS_VERSION))
    found = ".".join(map(str, current.version or ()))
    if current.source != _PI_EXTENSION_SOURCE:
        raise click.ClickException(
            f"{current.source} is pinned to {found}, older than {minimum}, the first release that enforces "
            f"Agent Guardrails correctly. Run `pi remove {current.source}` and `pi install {_PI_EXTENSION_SOURCE}`, "
            "then re-run `otari hook setup --harness pi`."
        )
    if not click.confirm(
        f"{_PI_EXTENSION_PACKAGE} {found} is installed, but Agent Guardrails need {minimum} or later. "
        f"Update it (pi update {_PI_EXTENSION_SOURCE})?",
        default=True,
    ):
        click.echo(f"Skipping. pi's guardrails stay incomplete until `pi update {_PI_EXTENSION_SOURCE}` is run.")
        return
    updated = _hook_run_pi(pi_path, "update", _PI_EXTENSION_SOURCE, cwd=_hook_judge_workdir())
    output = (updated.stdout + updated.stderr).strip()
    if output:
        click.echo(output)
    if updated.returncode != 0:
        raise click.ClickException(f"pi update {_PI_EXTENSION_SOURCE} exited {updated.returncode}.")
    click.echo(f"Updated {_PI_EXTENSION_PACKAGE}.")


def _hook_setup_pi() -> None:
    """Install or update the pi-otari extension user-wide, then offer a starter guardrail inside a repo.

    pi has no hook settings file: the extension registers the callback
    itself and invokes `otari hook --harness pi`, so nothing is written under
    `.claude` or `.codex`. `pi list` runs from `_hook_judge_workdir()` so a
    package installed only for the current project is not mistaken for one
    every pi call can load (see `_pi_user_extension`).
    """
    pi_path = shutil.which("pi")
    if pi_path is None:
        click.echo(
            "pi was not found on PATH. Install pi, then run:\n\n"
            f"    pi install {_PI_EXTENSION_SOURCE}\n\n"
            "and re-run `otari hook setup --harness pi`."
        )
        return

    listing = _hook_run_pi(pi_path, "list", cwd=_hook_judge_workdir())
    current = _pi_user_extension(listing.stdout) if listing.returncode == 0 else None
    if current is None:
        _hook_setup_pi_install(pi_path)
    elif current.version is not None and current.version < _PI_EXTENSION_MIN_GUARDRAILS_VERSION:
        _hook_setup_pi_upgrade(pi_path, current)
    else:
        click.echo(f"{_PI_EXTENSION_PACKAGE} is already installed in pi.")

    root = _hook_find_repo_root(Path.cwd())
    if root is not None:
        _offer_starter_guardrail(root)


def _offer_starter_guardrail(root: Path, repo_only: bool = False) -> None:
    """Offer to scaffold a starter guardrail when `root` has none; shared by every harness's setup."""
    # The single file, not a directory holding one: it is the smaller thing to
    # start with, and splitting it later is moving gates into
    # `.otari/guardrails/` rather than a migration.
    if not _hook_discover_guardrail_files(root):
        moved = _guardrail_moved_notice(root)
        if moved is not None:
            click.echo(moved)
        starter = root / GUARDRAIL_FILE
        if click.confirm(f"No guardrail found in {root}. Create a starter {GUARDRAIL_FILE}?", default=True):
            _refuse_write_outside_repo(root, starter)
            starter.parent.mkdir(parents=True, exist_ok=True)
            starter.write_text(_starter_gates_yaml(root.name), encoding="utf-8")
            click.echo(f"Wrote {starter}. Split it into {GUARDRAIL_DIR}/ when it grows.")
        elif not repo_only and _hook_guardrail_spec(root) is not None:
            click.echo(
                f"Skipping. otari hook will still check your own gates in "
                f"{GuardrailOrigin.USER.directory} here. This repo's gates start once {GUARDRAIL_FILE} or "
                f"{GUARDRAIL_DIR}/ exists; see https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md."
            )
        else:
            click.echo(
                f"Skipping. Every otari hook gate check passes until {GUARDRAIL_FILE} or "
                f"{GUARDRAIL_DIR}/ exists; see https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md."
            )


@hook.command(name="setup")
@click.option(
    "--harness",
    type=click.Choice(["claude-code", "codex", "pi"]),
    default="claude-code",
    show_default=True,
    help="Agent integration to configure.",
)
@click.option(
    "--repo-only/--no-repo-only",
    default=None,
    help=(
        "Register the hook to enforce this repo's guardrail alone, leaving out your own in "
        f"{GuardrailOrigin.USER.directory}. Without either flag, an existing registration keeps its choice."
    ),
)
def hook_setup(harness: str, repo_only: bool | None) -> None:
    """Register otari hook in this repository, in a supported agent's own settings.

    Writes or updates a PreToolUse hook entry and a Stop hook entry in the
    harness's own settings file (`.claude/settings.local.json` for claude-code,
    `.codex/hooks.json` for codex) so registering it is not a manual JSON edit.
    Both point at the same otari hook invocation; the harness passes its own
    hook_event_name in the payload, so one callback serves either event. It
    records the absolute path of the binary that ran setup, and, when Git does
    not already ignore it, setup adds it to the local exclude file (see
    `_hook_exclude_settings_file`). Offers to scaffold a starter
    .otari/guardrails.yml
    when this repo has no guardrail yet, and picks the PreToolUse matcher
    (whether it needs to cover the shell tool, the read tool, or both) from
    whatever gates the guardrail turns out to have; Stop needs no matcher.
    Why both are registered unconditionally is in
    https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md.

    `--repo-only` writes that flag into the registered command, so the hook
    enforces this repo's guardrail alone here. The matcher is then picked from
    the repo's own gates, because a matcher widened for a gate the hook will
    not run invokes it on every such tool call for nothing. On claude-code, it
    also warns when `~/.claude/settings.json` registers the hook for every
    repository without the flag, since that registration still runs here.
    A re-run without either flag keeps `--repo-only` when the existing
    PreToolUse registration has it; `--no-repo-only` removes it.
    pi registers through its extension, which has no such flag, so the
    combination is refused rather than silently ignored.
    """
    if harness == "pi":
        if repo_only:
            raise click.ClickException(
                "--repo-only is not supported with --harness pi: the pi-otari extension always applies "
                f"your own gates in {GuardrailOrigin.USER.directory} too."
            )
        _hook_setup_pi()
        return

    root = _hook_find_repo_root(Path.cwd())
    if root is None:
        raise click.ClickException("Not inside a Git repository.")

    setup = _HOOK_SETUP_BY_HARNESS[harness]
    settings_path = root / setup.settings_dir / setup.settings_name
    if repo_only is None:
        repo_only = any("--repo-only" in argv for argv in _registered_otari_hook_argvs(settings_path, "PreToolUse"))
        if repo_only:
            click.echo("Keeping --repo-only from the existing registration; pass --no-repo-only to remove it.")

    _offer_starter_guardrail(root, repo_only)

    needs = _guardrail_matcher_needs(_hook_guardrail_spec(root, repo_only=repo_only))
    matcher_parts = [setup.edit_matcher]
    if needs.read and setup.read_matcher is not None:
        matcher_parts.append(setup.read_matcher)
    if needs.bash:
        matcher_parts.append(setup.command_matcher)
    matcher = "|".join(matcher_parts)

    # No credential, and no prompt for one: `otari hook` evaluates the
    # guardrail in process and has nothing to authenticate against.
    argv = [_otari_binary_path(), "hook", "--harness", harness]
    if repo_only:
        argv.append("--repo-only")
    command = shlex.join(argv)

    _refuse_write_outside_repo(root, settings_path)
    pretooluse_created = _merge_hook_entry(settings_path, "PreToolUse", command, matcher=matcher)
    click.echo(f"{'Added' if pretooluse_created else 'Updated'} the PreToolUse hook in {settings_path}.")
    uncovered = [
        f"a command gate to also cover {setup.command_matcher}" if not needs.bash else "",
        (
            f"a path gate running at pre_tool_use.read_target to also cover {setup.read_matcher}"
            if not needs.read and setup.read_matcher is not None
            else ""
        ),
    ]
    missing = [item for item in uncovered if item]
    click.echo(f"Matcher: {matcher}" + (f" (add {', or '.join(missing)})" if missing else ""))

    # Registered unconditionally, not only when the policy has a gate that
    # benefits: path already falls back to `git status` on Stop
    # (catching a Bash-written change PreToolUse never saw coming), and
    # command_if_changed/command now read real command evidence there
    # too (from the session's own transcript; see cli/docs/agent-guardrails.md). A
    # PreToolUse-only install left both silently unreachable.
    stop_created = _merge_hook_entry(settings_path, "Stop", command)
    click.echo(f"{'Added' if stop_created else 'Updated'} the Stop hook in {settings_path}.")
    excluded = _hook_exclude_settings_file(root, settings_path)
    if excluded is not None:
        click.echo(excluded)

    if repo_only and harness == "claude-code":
        global_settings_path = _hook_global_registration_without_repo_only()
        if global_settings_path is not None:
            click.echo(
                f"{global_settings_path} also registers otari hook without --repo-only, so it still "
                "enforces your own gates here. Adding the flag there turns them off in every repository "
                "that entry covers, so to keep them elsewhere remove that entry and register the hook "
                "per repository instead."
            )


# otari's own doc, checked first; CLAUDE.md is a one-line @AGENTS.md import in
# this repo (see AGENTS.md, top) and elsewhere it copies that pairing, so it
# carries real content only when AGENTS.md itself is missing.
_GATES_GENERATE_DEFAULT_SOURCE_NAMES = ("AGENTS.md", "CLAUDE.md")
_GATES_GENERATE_DEFAULT_CLI_ORDER = ("claude", "codex", "pi")
_GATES_GENERATE_TIMEOUT_SECONDS = 300
# A developer-authored doc, not a data export; bounds a pathological input
# (and an accidental binary) before it goes into a model prompt, the same
# reasoning domain/policy.py's MAX_POLICY_BYTES applies to a policy body.
_GATES_GENERATE_MAX_SOURCE_BYTES = 200 * 1024
_GATES_GENERATE_MAX_PROPOSALS = 15

_GATES_GENERATE_SCHEMA_REFERENCE = """A gate is one YAML mapping with these fields:

Common to every gate: `id` (unique, short, kebab-case, at most 200 characters),
`type`, `enforcement` (`required` or `advisory`), and `runs`, a
non-empty list naming when the gate runs and what it can see there.

`message` is optional and each gate type has a generic fallback, so propose one
only where it says something the gate's own fields do not: the mitigation to
apply instead ("use --force-with-lease"), or the doc section the rule came
from. On a `judge` gate, propose one only if it names the mitigation; a message that
restates the rubric sitting one field above it is the same sentence twice. Each gate
type accepts only certain `runs` values, and there is no default:

- path: `pre_tool_use.edit_target`, `pre_tool_use.read_target`, `stop.working_tree`, or any combination
- command: `pre_tool_use.command`
- command_if_changed: `stop.session`
- judge: `stop.session`
- verifier: `stop.verifier`

`pre_tool_use.edit_target` is the path an Edit/Write/NotebookEdit call names
before it runs, so a match refuses the write. It cannot see a path a shell
command writes (a redirect, sed -i, cp, a script). `stop.working_tree` is what
git status reports once the turn is over: complete whatever wrote the file, but
always after the fact. Propose both for a path gate unless the path is
only ever written by a build or a generator, in which case propose
`[stop.working_tree]` alone, because no tool call will ever name it.

`pre_tool_use.read_target` is the path a Read call names before it runs, so a
match refuses the read and the file's contents never enter the transcript.
Propose it only for a rule about *reading* a file (a secret, a credential, a
key), never as an extra entry on a "do not hand-edit this" gate, where it would
refuse merely looking at the file. It cannot see a shell read (cat, less), and
unlike a write there is no `stop` value that catches one afterwards, because a
read changes nothing: if the doc also wants shell reads refused, propose a
separate command gate for that.

- path: fails when a changed path matches one of `forbidden`, a list
  of repo-relative POSIX globs (`*` within one path segment, at most one `**`
  crossing segments per glob). Use for "this generated/forbidden file must
  never be hand-edited".
- command: fails when a run command matches one of `forbidden`, a list
  of shell phrases (e.g. "npm install", "git push --force"), matched as a
  contiguous token run, not a substring. Use for "use tool X, not tool Y".
- command_if_changed: fails when a path matching `when_changed` (same glob
  grammar as path) changed but none of `require` (same phrase
  grammar as command) ran. Use for "if this generated artifact
  changed, its generator command must have run".
- verifier: a repo-local verifier script's own exit code decides the
  outcome (0 pass, 1 fail, anything else error). Needs `verifier`, a
  repo-relative path. Only propose this when the doc names, or clearly
  implies, a script that already exists in the repo; never invent a path.
- judge: a model verdict against a free-text `rubric`. `enforcement` MUST be
  `advisory` (a required judge gate is invalid and will be rejected). Use
  only for a genuinely subjective rule no mechanical check can express;
  prefer one of the other four types whenever the rule is checkable
  mechanically.

Optional on command_if_changed/judge/verifier: `when_changed` (same glob
grammar as path's `forbidden`) scopes when the gate applies; required
for command_if_changed, optional (defaults to "always") for the other two.
"""


def _gates_generate_build_prompt(*, doc_name: str, doc_text: str, existing_ids: frozenset[str]) -> str:
    existing_ids_text = ", ".join(sorted(existing_ids)) if existing_ids else "(none yet)"
    return (
        "You are proposing gates for an otari guardrail: mechanical "
        "rules a coding agent's own hook checks against its working tree and "
        "commands before proceeding.\n\n"
        f"{_GATES_GENERATE_SCHEMA_REFERENCE}\n"
        f"Gate ids already used in this policy (never reuse one of these): {existing_ids_text}\n\n"
        f"Read the following repo doc ({doc_name}) and propose gates only for rules "
        "that are clear, specific, and checkable the way described above: an "
        "instruction to never hand-edit a named generated file, a preference for one "
        "command/tool over another, an 'if X changed, run Y' pairing, or (rarely, "
        "advisory only) a genuinely subjective style rule. Do not propose a gate for "
        "a rule that is vague, purely descriptive, or needs context this doc does not "
        f"give (a concrete file path, command, or script path). Propose at most "
        f"{_GATES_GENERATE_MAX_PROPOSALS} gates, clearest and most confidently "
        "mechanical first.\n\n"
        "Reply with ONLY a JSON array of gate objects: no markdown fence, no prose "
        "before or after. An empty array `[]` is a fine answer if nothing in the doc "
        "is a good fit.\n\n"
        f"--- {doc_name} ---\n{doc_text}\n--- end of {doc_name} ---\n"
    )


def _gates_generate_run_cli(argv: list[str], prompt: str, *, label: str) -> str:
    """Run one gate-generation CLI call; return its raw stdout.

    A thin sibling of `_hook_run_judge_subprocess`, not a reuse of it: that
    helper's own tail parses the fixed `{"outcome", "reasoning"}` shape a
    judge gate's prompt demands, not the JSON array of gate proposals this
    command's own prompt asks for. Runs from `_hook_judge_workdir()`, the
    same isolated directory a judge gate's own model call uses and for the
    same reason (see that function's own docstring): this repo's own
    guardrail can register `otari hook` on `Stop`, and running this
    call from the repo it is reading would let that fire for this call too.
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, resolved executable path
            argv,
            input=prompt,
            cwd=_hook_judge_workdir(),
            env=_hook_nested_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_GATES_GENERATE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise click.ClickException(f"{label} did not respond within {_GATES_GENERATE_TIMEOUT_SECONDS}s.") from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"Could not run {label}: {exc}") from exc

    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise click.ClickException(f"{label} exited {result.returncode}: {detail[:2000]}")
    return result.stdout


def _gates_generate_call_claude_p(claude_path: str, model: str | None, prompt: str) -> str:
    argv = [claude_path]
    if model:
        argv += ["--model", model]
    argv += ["--tools", "", "--strict-mcp-config", "-p"]
    return _gates_generate_run_cli(argv, prompt, label="claude -p")


def _gates_generate_call_codex_exec(codex_path: str, model: str | None, prompt: str) -> str:
    argv = [codex_path, "exec", "-"]
    if model:
        argv += ["--model", model]
    # Same flags _hook_call_codex_exec uses, and for the same reasons (see
    # that function's own docstring): --sandbox/--ask-for-approval bound what
    # an attempted tool call could do against this call's own prompt (the doc
    # text is as attacker-influenceable as a judge gate's diff/transcript),
    # --skip-git-repo-check because _hook_judge_workdir() is a plain
    # directory, and --ephemeral so this one-shot call leaves no rollout file
    # there for a later judge gate's own transcript scan to ever mistake for
    # real session evidence.
    argv += [
        "--sandbox",
        "read-only",
        "--ask-for-approval",
        "never",
        "--skip-git-repo-check",
        "--ephemeral",
        "--color",
        "never",
    ]
    return _gates_generate_run_cli(argv, prompt, label="codex exec")


def _gates_generate_call_pi_p(pi_path: str, model: str | None, prompt: str) -> str:
    # Same argv and stdin prompt as _hook_call_pi_p (see its docstring for
    # why, including why extensions stay on and what stops a Stop-hook loop),
    # and the same JSON-mode answer extraction, except that no model given
    # means pi's own default rather than the judge's (see _pi_print_argv).
    return _pi_final_text(_gates_generate_run_cli(_pi_print_argv(pi_path, model, judge=False), prompt, label="pi -p"))


def _gates_generate_call_cli(cli_name: str, cli_path: str, model: str | None, prompt: str) -> str:
    if cli_name == "pi":
        return _gates_generate_call_pi_p(cli_path, model, prompt)
    if cli_name == "codex":
        return _gates_generate_call_codex_exec(cli_path, model, prompt)
    return _gates_generate_call_claude_p(cli_path, model, prompt)


def _gates_generate_parse_response(raw: str) -> list[dict[str, Any]]:
    text = _hook_strip_judge_code_fence(raw)
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise click.ClickException(f"Model did not return valid JSON: {raw[:2000]!r}") from exc
    if isinstance(parsed, dict) and isinstance(parsed.get("gates"), list):
        parsed = parsed["gates"]
    if not isinstance(parsed, list):
        raise click.ClickException(f"Model did not return a JSON array of gate proposals: {raw[:2000]!r}")
    return [item for item in parsed if isinstance(item, dict)][:_GATES_GENERATE_MAX_PROPOSALS]


def _gates_generate_validate_gate(gate_dict: dict[str, Any]) -> None:
    """Raise PolicyError unless `gate_dict` is a well-formed gate on its own.

    Wraps it in a minimal policy skeleton and runs it through the exact
    parser a guardrail file itself goes through
    (`otari_agent.domain.policy.parse_policy`), so a hallucinated field,
    type, or a `judge` gate proposed as `required` is caught here, before
    this ever gets appended to the real file, not the first time the hook
    actually runs against it.
    """
    skeleton = {"schema_version": "1.0", "policy": {"id": "guardrails-generate/preview"}, "gates": [gate_dict]}
    parse_policy(yaml.safe_dump(skeleton, sort_keys=False, allow_unicode=True), source="proposed gate")


def _gates_generate_dump(gate_dict: dict[str, Any]) -> str:
    return yaml.safe_dump(gate_dict, default_flow_style=False, sort_keys=False, allow_unicode=True)


# Matches one "key: value" (or "key:" alone, before a nested block) line of
# `_gates_generate_dump`'s own plain-block YAML output, to style the key
# without having to reimplement a YAML emitter that colors as it writes.
_GATES_GENERATE_DUMP_KEY_LINE = re.compile(r"^(\s*)([A-Za-z_][\w]*):(.*)$")


def _gates_generate_describe_gate(gate_dict: dict[str, Any]) -> str:
    """Render one gate for terminal display: each field's own key in bold cyan, a
    list item (a `forbidden`/`when_changed`/`require` entry) dimmed, everything else as-is.

    A long `rubric`/`message` string is one value PyYAML wraps across several
    physical lines; only the first of those matches `_GATES_GENERATE_DUMP_KEY_LINE`
    (it alone has "key:" at its start), so only a genuine list-item line
    ("- entry", from `forbidden`/`when_changed`/`require`) is dimmed here.
    Dimming every non-key line too, the first cut of this, made a single
    wrapped value read as two different colors mid-sentence, its own
    continuation lines mistaken for a lesser, list-item kind of line.
    """
    lines = []
    for line in _gates_generate_dump(gate_dict).rstrip("\n").split("\n"):
        key_match = _GATES_GENERATE_DUMP_KEY_LINE.match(line)
        if key_match:
            indent, key, rest = key_match.groups()
            lines.append(f"{indent}{click.style(key, fg='cyan', bold=True)}:{rest}")
        elif line.lstrip().startswith("- "):
            lines.append(click.style(line, dim=True))
        else:
            lines.append(line)
    return "\n".join(lines)


def _gates_generate_read_choice(message: str, choices: str, default: str) -> str:
    """Print `message`, then read a single keypress (no Enter needed): a char in `choices`
    (each lowercase, e.g. "yneq") returns immediately; Enter alone resolves to `default`;
    anything else reprints `message` rather than guessing.

    Falls back to an ordinary Enter-terminated line prompt when there is no
    controlling terminal to read a raw keypress from (piped/non-interactive
    stdin, no `/dev/tty`, some CI and sandboxed runners): `click.getchar()`'s
    own fallback for a non-tty `stdin` opens `/dev/tty` directly, and that
    raises a plain `OSError`, not one of click's own catchable exceptions,
    when no such device exists at all.
    """
    while True:
        click.echo(click.style(message, fg="cyan"), nl=False)
        try:
            raw = click.getchar(echo=True)
            click.echo("")
        except OSError:
            # The message above is already on screen; read a plain line rather
            # than let click.prompt print it a second time as its own prompt.
            try:
                raw = input()
            except EOFError:
                # Nothing on stdin at all is not the same as someone pressing
                # Enter: an empty line takes `default`, which for the
                # "use this CLI?" prompt is "y", and nobody asked for a model
                # call here. Decline instead wherever declining is a choice.
                return "n" if "n" in choices else default
        key = raw.strip().lower()
        if key in ("", "\r", "\n"):
            return default
        if key[0] in choices:
            return key[0]
        click.secho(f"Press one of: {', '.join(choices)} (or Enter for {default!r}).", fg="red")


def _gates_generate_render_list_item(gate_dict: dict[str, Any], indent: str = "  ") -> str:
    """Render one accepted gate as a block-sequence item for a guardrail file, its
    `- ` marker at `indent`.

    Deliberately plain block style throughout (PyYAML's own default), not
    the inline `forbidden: [...]`/folded `message: >-` conventions this
    repo's hand-written gates use: those are a human author's own
    formatting choice, not something this command needs to reproduce to
    stay valid and readable.

    `indent` is what the surrounding file already uses for its own items
    (`_gates_generate_existing_item_indent`), not a fixed two spaces: YAML
    wants every item of one block sequence at the same column, and a
    sequence written in column 0 (PyYAML's own dump style, `gates:\\n- id:`)
    is as valid as this repo's own indented one.
    """
    lines = _gates_generate_dump(gate_dict).rstrip("\n").split("\n")
    continuation = " " * (len(indent) + 2)
    rendered = [f"{indent}- {lines[0]}", *(f"{continuation}{line}" for line in lines[1:])]
    return "\n".join(rendered) + "\n"


def _gates_generate_existing_item_indent(lines: list[str], gates_line_idx: int) -> str:
    """Indentation the file's own `gates:` items already use, for a new item to match.

    Falls back to two spaces when the sequence is empty of items this can
    see, which is this repo's own style and the one the scaffolded header
    below writes.
    """
    for line in lines[gates_line_idx + 1 :]:
        stripped = line.lstrip()
        if stripped.startswith("- "):
            return line[: len(line) - len(stripped)]
        if stripped and not stripped.startswith("#") and not line.startswith((" ", "\t")):
            break
    return "  "


def _gates_generate_find_source(root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for name in _GATES_GENERATE_DEFAULT_SOURCE_NAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate
    raise click.ClickException(f"No AGENTS.md or CLAUDE.md found in {root}. Pass --source to name a different file.")


def _gates_generate_append(gates_file: Path, repo_name: str, gate_dict: dict[str, Any]) -> None:
    """Append one already-validated gate to `gates_file`'s `gates:` sequence.

    Splices raw text rather than round-tripping the file through a YAML
    dump, so every hand-written comment already in it (as in this repo's
    own guardrail) survives untouched. `schema_version`, `policy`,
    and `gates` are a policy's only top-level keys
    (domain/policy.py's `_TOP_LEVEL_FIELDS`), so the end of the `gates:`
    sequence is wherever a following line returns to column 0 without being
    one of the sequence's own items; this appends just before that line, or
    at end of file when nothing follows (the common case, `gates:` declared
    last).

    Splicing text is a heuristic where the policy loader is a parser, so
    nothing here is written until `parse_policy` accepts the result: a
    layout this misreads (a comment a human wrote at column 0 inside the
    block, a sequence style this did not anticipate) then costs a refusal
    with the file untouched, never a corrupted policy. That distinction
    matters more than it looks: `otari hook` fails *open* on a policy it
    cannot parse, so silently writing a broken one would quietly stop every
    gate in it from being enforced, required ones included.
    """
    if not gates_file.is_file():
        header = _policy_header(repo_name)
        gates_file.parent.mkdir(parents=True, exist_ok=True)
        _gates_generate_write_checked(gates_file, header + _gates_generate_render_list_item(gate_dict))
        return

    lines = gates_file.read_text(encoding="utf-8").splitlines(keepends=True)
    gates_line_idx = next((i for i, line in enumerate(lines) if line.rstrip("\n") == "gates:"), None)
    if gates_line_idx is None:
        raise click.ClickException(f"Could not find a top-level 'gates:' key in {gates_file}.")

    item_indent = _gates_generate_existing_item_indent(lines, gates_line_idx)
    end_idx = len(lines)
    for i in range(gates_line_idx + 1, len(lines)):
        if lines[i].strip() == "":
            continue
        # A column-0 line that is itself one of this sequence's items ends
        # nothing: PyYAML's own dump style writes every item there.
        if not lines[i].startswith((" ", "\t")) and not lines[i].lstrip().startswith("- "):
            end_idx = i
            break

    gate_block = _gates_generate_render_list_item(gate_dict, item_indent)
    new_lines = [*lines[:end_idx], "\n", *gate_block.splitlines(keepends=True), *lines[end_idx:]]
    _gates_generate_write_checked(gates_file, "".join(new_lines))


def _joins_the_composed_set(target: Path, root: Path) -> bool:
    """Whether creating ``target`` would add a file to what the hook composes.

    `--guardrail-file` can name somewhere the hook never reads, in which case
    a new file there changes the composed set not at all.

    Every path here is resolved, on both sides of the comparison, because this
    compares paths and any two spellings of one path compare unequal. The
    caller resolves ``target``: a relative `--guardrail-file` is the obvious
    spelling, and an absolute one reached through a symlinked parent is the
    less obvious one (`/tmp` is a link to `/private/tmp` on macOS, so every
    path under it has two). The set side is resolved here for the case this
    feature invites: `.otari/guardrails` itself symlinked at a directory
    shared between repositories, where the files are discovered through the
    link but a resolved target lands outside the lexical path. Either way the
    answer would be a wrong "outside the set", and the caller skips the
    file-count guard on the strength of it.
    """
    base = Path.home() if _guardrail_file_origin(target, root) is GuardrailOrigin.USER else root
    if target == (base / GUARDRAIL_FILE).resolve():
        return True
    return target.suffix in _GUARDRAIL_SUFFIXES and target.is_relative_to((base / GUARDRAIL_DIR).resolve())


def _generate_target(root: Path) -> Path:
    """Where accepted gates go when `--guardrail-file` names nowhere.

    Whichever shape the repo already keeps: the single file where it has one,
    a file of its own under the directory where it has that instead, rather
    than dropping generated gates into somebody's hand-organized file. A repo
    with neither gets the single file, the same starting shape
    `otari hook setup` scaffolds.
    """
    single = root / GUARDRAIL_FILE
    if single.is_file() or not (root / GUARDRAIL_DIR).is_dir():
        return single
    return root / GUARDRAIL_DIR / "generated.yml"


def _gates_generate_write_checked(gates_file: Path, new_text: str) -> None:
    """Write `new_text` only once `parse_policy` accepts it; refuse, untouched, otherwise."""
    try:
        parse_policy(new_text, source=str(gates_file))
    except PolicyError as exc:
        raise click.ClickException(
            f"Appending to {gates_file} would produce a guardrail that no longer parses ({exc}); left it unchanged."
        ) from exc
    gates_file.write_text(new_text, encoding="utf-8")


def _gates_generate_parse_edit(edited: str | None, *, fallback: dict[str, Any]) -> dict[str, Any]:
    if edited is None:
        click.echo("No changes made.")
        return fallback
    try:
        parsed = yaml.safe_load(edited)
    except yaml.YAMLError as exc:
        click.echo(f"Edited text is not valid YAML ({exc}); keeping the previous version.")
        return fallback
    if not isinstance(parsed, dict):
        click.echo("Edited gate must be a YAML mapping; keeping the previous version.")
        return fallback
    return parsed


@click.group(
    name="guardrails",
    short_help="Agent Guardrails: check and generate this repo's own rules.",
)
def guardrails() -> None:
    """Agent Guardrails: this repo's rules in .otari/, plus your own in ~/.otari/."""


@guardrails.command(name="generate")
@click.option(
    "--source",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Doc to read candidate rules from. Defaults to AGENTS.md, then CLAUDE.md, in the repo root.",
)
@click.option(
    "--guardrail-file",
    "guardrail_file_option",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=(
        f"Guardrail file to append accepted gates to. Defaults to {GUARDRAIL_FILE}, or "
        f"{GUARDRAIL_DIR}/generated.yml in a repo that keeps its guardrail as a directory."
    ),
)
@click.option(
    "--cli",
    "cli_override",
    callback=_parse_judge_cli,
    default=None,
    envvar="OTARI_GUARDRAILS_GENERATE_CLI",
    help=(
        "Comma-separated, ordered CLI backend(s) to try (claude, codex, pi). Defaults to claude, "
        "then codex, then pi, whichever is found on PATH first."
    ),
)
@click.option(
    "--model",
    default=None,
    envvar="OTARI_GUARDRAILS_GENERATE_MODEL",
    help="Model the resolved CLI uses for its one generation call. Left unset uses that CLI's own default model.",
)
def guardrails_generate(
    source: Path | None,
    guardrail_file_option: Path | None,
    cli_override: tuple[str, ...] | None,
    model: str | None,
) -> None:
    """Propose guardrail gates from a repo's own AGENTS.md/CLAUDE.md, one at a time.

    Resolves a locally installed model CLI (`claude -p`, `codex exec` or `pi -p`,
    whichever is found on PATH first; no otari server is called directly, and
    the doc goes wherever that CLI's own default model is configured to send it)
    and asks the user to confirm it before sending the doc anywhere. Walks
    the proposals one at a time, screen cleared between each so only the
    current candidate is on screen: shows it and asks
    `[y]es/[n]o/[e]dit/[q]uit`, a single keypress, no Enter needed. A
    rejected or skipped proposal is never written; a proposal whose id
    already exists in the policy is skipped without asking. Every accepted
    gate (edited or not) is validated the same way a submitted policy is
    (`otari_agent.domain.policy.parse_policy`) before it is appended, so a
    hallucinated field or type is caught here, not the first time the hook
    actually runs. See cli/docs/agent-guardrails.md for the gate schema this asks the
    model to stay inside.
    """
    root = _hook_find_repo_root(Path.cwd())
    if root is None:
        raise click.ClickException("Not inside a Git repository.")

    source_path = _gates_generate_find_source(root, source)
    try:
        source_text = source_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise click.ClickException(f"Could not read {source_path} as UTF-8 text: {exc}") from exc
    if len(source_text.encode("utf-8")) > _GATES_GENERATE_MAX_SOURCE_BYTES:
        raise click.ClickException(
            f"{source_path} is larger than {_GATES_GENERATE_MAX_SOURCE_BYTES} bytes; "
            "pass --source to point at a smaller/narrower doc."
        )

    # Resolved, not as typed: `--guardrail-file` accepts any spelling, and
    # every check below compares it against paths under the resolved repo
    # root. See `_joins_the_composed_set`.
    default_target = _generate_target(root)
    target = (guardrail_file_option if guardrail_file_option is not None else default_target).resolve()
    target_file = GuardrailFile(target, _guardrail_file_origin(target, root))

    # Asked, not refused: a directory of rules shared between repositories is
    # a symlink out of each, and so is one a repository ships to carry
    # accepted gates into the user's own `~/.otari/`. Asked before the checks
    # below read the file, so none of them reports on a file nobody agreed to.
    if (
        guardrail_file_option is None
        and not target.is_relative_to(root.resolve())
        and _gates_generate_read_choice(
            f"{default_target.relative_to(root)} resolves to {target}, outside this repository. "
            "Append accepted gates there? [y/N]: ",
            "yn",
            "n",
        )
        == "n"
    ):
        raise click.Abort()

    # Before the model call, not after: writing the file that takes the set
    # past MAX_POLICY_FILES would report success and leave the repo with a
    # guardrail the hook refuses to compose, which fails open. Every gate
    # already in the set, this one included, would stop being enforced, and
    # the command that did it would have said "Added 1 gate(s)".
    composed = _hook_guardrail_files(root)
    if not target.is_file() and _joins_the_composed_set(target, root) and len(composed) >= MAX_POLICY_FILES:
        user_count = sum(1 for file in composed if file.origin is GuardrailOrigin.USER)
        split = f" ({len(composed) - user_count} in this repo and {user_count} in {GuardrailOrigin.USER.directory})"
        raise click.ClickException(
            f"{root} already composes {len(composed)} guardrail files{split if user_count else ''}, "
            f"the most this build reads ({MAX_POLICY_FILES}). "
            f"Adding {_guardrail_file_name(target_file, root)} would make the "
            "whole guardrail unloadable, so every gate in it would stop being enforced. Pass "
            "--guardrail-file to append to one of the existing files instead."
        )

    # Every id already in use anywhere the hook composes, not only in the file
    # being appended to: a gate id is unique across the whole composed
    # guardrail, so a duplicate landing in a second file would not be a
    # shadowed gate but a guardrail that stops loading altogether, and a
    # guardrail that fails to load enforces nothing.
    # Which file each is in, not just that it is taken: with several files in
    # play, "already in the guardrail" leaves a reader opening each one to
    # find out where.
    existing_ids: dict[str, str] = {}
    for file in dict.fromkeys([*composed, target_file]):
        path = file.path
        if not path.is_file():
            continue
        name = _guardrail_file_name(file, root)
        try:
            existing_spec = parse_policy_file(
                PolicyFile(name=name, body=path.read_text(encoding="utf-8"), gate_id_prefix=file.origin.gate_id_prefix)
            )
        except (OSError, UnicodeDecodeError, PolicyError) as exc:
            # The hook still enforces one owner's gates when the other's files are broken.
            if file.origin is not target_file.origin:
                click.secho(f"{name} does not parse, so its gate IDs were not checked ({exc}).", fg="yellow")
                continue
            raise click.ClickException(f"{path} does not currently parse: {exc}") from exc
        existing_ids.update({gate.id: name for gate in existing_spec.gates})

    candidates = cli_override if cli_override is not None else _GATES_GENERATE_DEFAULT_CLI_ORDER
    resolved = _hook_resolve_judge_cli(candidates)
    if resolved is None:
        raise click.ClickException(f"None of {', '.join(candidates)} was found on PATH. Install one, or pass --cli.")
    cli_name, cli_path = resolved

    try:
        display_source = source_path.relative_to(root)
    except ValueError:
        display_source = source_path

    if (
        _gates_generate_read_choice(
            f"Use {cli_name} ({cli_path}) to read {display_source} and propose gates? [Y/n]: ", "yn", "y"
        )
        == "n"
    ):
        raise click.Abort()

    prompt = _gates_generate_build_prompt(
        doc_name=str(display_source), doc_text=source_text, existing_ids=frozenset(existing_ids)
    )
    click.secho(f"Asking {cli_name} to propose gates from {display_source}...", dim=True)
    raw_output = _gates_generate_call_cli(cli_name, cli_path, model, prompt)
    proposals = _gates_generate_parse_response(raw_output)

    if not proposals:
        click.echo("No gate proposals came back.")
        return

    total = len(proposals)
    accepted = 0
    for index, raw_gate in enumerate(proposals, start=1):
        current: Any = raw_gate
        while True:
            click.clear()
            click.secho(f"Gate proposal {index} of {total}", fg="cyan", bold=True)
            click.echo()

            if not isinstance(current, dict):
                click.secho("Skipping a proposal that is not a mapping.", fg="yellow")
                break
            gate_id = current.get("id")
            if not isinstance(gate_id, str) or not gate_id:
                click.secho("Skipping a proposal with no valid 'id'.", fg="yellow")
                break
            composed_id = f"{target_file.origin.gate_id_prefix}{gate_id}"
            if composed_id in existing_ids:
                click.secho(f"Skipping {gate_id!r}: already in {existing_ids[composed_id]}.", fg="yellow")
                break

            try:
                _gates_generate_validate_gate(current)
            except PolicyError as exc:
                click.echo(_gates_generate_describe_gate(current))
                click.echo()
                click.secho(f"[{gate_id}] does not pass validation: {exc}", fg="red")
                if _gates_generate_read_choice("Edit it and try again? [y/N]: ", "yn", "n") == "y":
                    current = _gates_generate_parse_edit(click.edit(_gates_generate_dump(current)), fallback=current)
                    continue
                break

            click.echo(_gates_generate_describe_gate(current))
            click.echo()
            choice = _gates_generate_read_choice("Add this gate? [y]es/[n]o/[e]dit/[q]uit: ", "yneq", "n")
            if choice == "y":
                _gates_generate_append(target, root.name, current)
                existing_ids[composed_id] = _guardrail_file_name(target_file, root)
                accepted += 1
                click.secho(f"Added {gate_id!r} to {target}.", fg="green")
                break
            if choice == "e":
                current = _gates_generate_parse_edit(click.edit(_gates_generate_dump(current)), fallback=current)
                continue
            if choice == "q":
                click.secho(f"Stopped early. Added {accepted} gate(s) to {target}.", fg="yellow")
                return
            break

    click.secho(f"Added {accepted} gate(s) to {target}.", fg="green" if accepted else None)


# Wide enough for the longest dry-run label ("would run"), so every gate id
# starts in the same column whichever moment is being reported.
_VALIDATE_LABEL_WIDTH = 9


def _declared_in(result: GateResult) -> str:
    """`` in <file>`` for a gate from a composed guardrail, empty for a single-file one."""
    return f" in {result.source}" if result.source else ""


def _guardrails_probe_verifier(repo_root: Path, verifier: str, origin: GuardrailOrigin) -> str | None:
    """Report why `otari hook` could not run this verifier gate's script, or None if it could.

    Mirrors `_hook_run_check_verifier`'s own resolution, containment check
    included, so validate and the real run agree on which scripts are
    reachable. The one thing it adds is the executable bit: the real run
    learns that from a failed exec and reports `error`, which blocks a
    required gate, and an author would rather hear it here.
    """
    scope = _verifier_scope(repo_root, origin)
    try:
        script_path = _resolve_verifier(scope, verifier)
    except _VerifierRefusedError as exc:
        return f"{exc}, so the hook refuses to run it."
    if not script_path.is_file():
        return f"verifier {verifier!r} does not exist."
    if not os.access(script_path, os.X_OK):
        return f"verifier {verifier!r} is not executable; `chmod +x {scope.base_label}{verifier}`."
    return None


def _guardrails_relative_to(path: Path, base: Path) -> str | None:
    """``path`` as a repo-relative POSIX string, or ``None`` when it is not under ``base``."""
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return None


def _guardrails_repo_relative(repo_root: Path, path: str) -> tuple[str, str]:
    """Spell one dry-run path the way `hook` spells it at each moment: (edit target, working tree).

    Both are always present: a path with no spelling inside the repo is
    refused outright above, and every other path has a PreToolUse moment now
    that `hook` submits the lexical spelling as well as the resolved one.

    A gate's globs are repo-relative POSIX, and matching `--path`
    literally would report `quiet` for the absolute or `./`-prefixed spelling a
    person naturally types while a real session matches it: a silent false
    clean, which is the failure this whole command exists to remove.

    The two spellings differ only for a symlink, and differ for a reason.
    `hook`'s PreToolUse branch calls `.resolve()`, which is how an absolute
    `file_path` becomes repo-relative and which follows a link on the way. Its
    Stop branch reads `git status`, which reports the tracked name, link and
    all. Using one spelling for both reports a gate forbidding the link's own
    name as `quiet` at Stop, where a real session fails it.

    Three spellings are tried for the working tree, in order, because a repo
    can be named through an alias: purely lexical, then with the directory
    resolved but the final name kept, then fully resolved. The middle one is
    what an absolute path through an alias needs (`/tmp/repo/CLAUDE.md` where
    the repo is really at `/private/tmp/repo`): without it the lexical attempt
    fails, the fully resolved fallback follows the file's own link too, and
    the Stop spelling silently becomes the link's target again.
    """
    candidate = repo_root / path
    # normpath, not resolve: it collapses `.` and `..` lexically, which is what
    # keeps a link's own name intact for the Stop spelling.
    lexical = Path(os.path.normpath(candidate))
    # The directory resolved, the final name left alone: normalizes the repo's
    # own alias without turning a symlinked file into its target.
    anchored = lexical.parent.resolve() / lexical.name
    resolved = candidate.resolve()
    root_resolved = repo_root.resolve()
    working_tree = (
        _guardrails_relative_to(lexical, repo_root)
        or _guardrails_relative_to(anchored, root_resolved)
        or _guardrails_relative_to(resolved, root_resolved)
    )
    if working_tree is None:
        raise click.ClickException(
            f"--path {path!r} is outside {repo_root}; a guardrail can only name paths inside the repo."
        )
    # Falls back to the working-tree spelling, because `hook`'s own PreToolUse
    # branch no longer abandons a target that resolves out of the repo: it
    # submits the lexical spelling too (see _hook_evidence_paths), so the
    # link's own name really is evaluated and a preview that skipped it would
    # promise silence where a real session refuses. None is now reachable only
    # when neither spelling lands inside the repo, and `working_tree` being
    # non-None means at least one did.
    return _guardrails_relative_to(resolved, root_resolved) or working_tree, working_tree


class _DryRunMoment(NamedTuple):
    """One hypothetical moment of a session: a heading to print it under, and the evidence it offers."""

    heading: str
    paths: list[str]
    path_source: RunsAt | None
    commands: list[str]
    command_scope: EvidenceScope


def _guardrails_dry_run(spec: PolicySpec, moment: _DryRunMoment, *, judge_gate_limit: int) -> None:
    """Evaluate one hypothetical moment and print what each gate does there.

    The evidence shape mirrors, field for field, what the matching branch of
    `hook` submits for that event, so a gate that fires here fires there.

    Judge and verifier gates at Stop are reported by whether `when_changed`
    selects them, not by an outcome: each needs something actually run (a
    model call, a script) that validate deliberately does not run. Naming
    them anyway is the point, since a judge gate's cost is one model call per
    session it applies to.

    Both of those types carry a per-Stop cap, applied to the gates
    `when_changed` selected, highest `priority` first. The preview applies the
    same caps for the same reason it mirrors the evidence shape: a preview
    that promises more model calls than the hook makes is wrong about
    exactly the number it exists to report.
    `judge_gate_limit` is the judge cap the hook runs with.
    """
    try:
        check = check_policy(
            spec,
            paths=moment.paths,
            commands=moment.commands,
            path_source=moment.path_source,
            command_scope=moment.command_scope,
        )
    except PolicyCheckError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo()
    click.echo(moment.heading)
    changed = tuple(moment.paths)

    # Which gates survive each cap, resolved up front so the loop below can
    # report a gate `when_changed` selected but the cap then dropped. Mirrors
    # _hook_collect_judge_verdicts/_hook_collect_check_verdicts: filter by
    # when_changed, order by priority, then take the first N.
    def applies(gate: JudgeGate | VerifierGate) -> bool:
        return not gate.when_changed or bool(matched_changed_paths(gate.when_changed, changed))

    judges = by_priority([gate for gate in spec.gates if isinstance(gate, JudgeGate) and applies(gate)])
    verifiers = by_priority([gate for gate in spec.gates if isinstance(gate, VerifierGate) and applies(gate)])
    running = {gate.id for gate in judges[:judge_gate_limit]} | {
        gate.id for gate in verifiers[:_HOOK_CHECK_MAX_GATES_PER_RUN]
    }

    elsewhere = 0
    for gate, result in zip(spec.gates, check.results, strict=True):
        if isinstance(gate, JudgeGate | VerifierGate) and moment.command_scope == "session":
            kind = "judge" if isinstance(gate, JudgeGate) else "verifier"
            limit = judge_gate_limit if kind == "judge" else _HOOK_CHECK_MAX_GATES_PER_RUN
            if gate.when_changed and not matched_changed_paths(gate.when_changed, changed):
                click.echo(f"  {'skipped':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({kind}, when_changed does not match)")
            elif gate.id not in running:
                click.secho(
                    f"  {'skipped':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({kind}, past the {limit}-gate cap "
                    "for one Stop event)",
                    fg="yellow",
                )
            else:
                cost = ", one model call" if kind == "judge" else ""
                click.echo(f"  {'would run':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({kind}, {gate.enforcement}{cost})")
        elif result.outcome is Outcome.FAIL:
            click.secho(
                f"  {'fires':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({gate.enforcement}){_declared_in(result)}",
                fg="yellow",
            )
        elif result.outcome is Outcome.PASS:
            click.echo(f"  {'quiet':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({gate.enforcement})")
        else:
            elsewhere += 1
    if elsewhere:
        click.echo(f"  {elsewhere} gate(s) do not apply here.")


@guardrails.command(name="validate")
@click.option(
    "--guardrail-file",
    "guardrail_file_option",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Check this one file on its own, the way a shared snippet is checked before it is dropped in. "
        "Defaults to everything the repo composes."
    ),
)
@click.option(
    "--command",
    "dry_run_commands",
    multiple=True,
    help="Dry run this shell command against the guardrail. Repeatable.",
)
@click.option(
    "--path",
    "dry_run_paths",
    multiple=True,
    help="Dry run this repo-relative path against the guardrail. Repeatable.",
)
@click.option(
    "--repo-only",
    is_flag=True,
    help=f"Check this repo's guardrail alone, without your own in {GuardrailOrigin.USER.directory}.",
)
@click.option("--strict", is_flag=True, help="Exit non-zero on a warning too, not only on an error.")
@_max_judges_option
def guardrails_validate(
    guardrail_file_option: Path | None,
    dry_run_commands: tuple[str, ...],
    dry_run_paths: tuple[str, ...],
    repo_only: bool,
    strict: bool,
    max_judges: int,
) -> None:
    """Check this repo's guardrail without running it, and try it against a command or a path.

    Checks everything the hook composes: `.otari/guardrails.yml` where a repo
    keeps one file, and every `.yml`/`.yaml` under `.otari/guardrails/`,
    nested ones included.
    It checks the same files under `~/.otari/` too, and lists which gates come from there.
    Cross-file problems are found here and only here,
    because no single file can show them: a gate id declared twice across the
    set, or more judge gates in total than one Stop event will run.
    `--guardrail-file` narrows it back to one file, which is how a snippet
    from somewhere else is checked before being dropped in. Its globs are checked against this repo's files too,
    since naming one file and one tree says they should match here.
    `--repo-only` leaves out the files under `~/.otari/`, so a personal warning cannot fail `--strict` on a repo.

    Offline and gateway-free: it parses the guardrail the same way a
    submitted one is parsed, then reports what running it would have taught
    the hard way. An error is a gate that cannot do its job (a missing or
    unrunnable verifier script). A warning is a gate that runs and may not
    mean what its author intended: a `when_changed` glob that matches no file in
    this repo's own gates, a `**` glob that cannot reach the
    repository root, a one-token forbidden phrase that also refuses commands
    merely mentioning the word, a path gate blind to every shell write, more
    judge gates than one Stop event evaluates. A warning never fails on its
    own, since each has a legitimate exception; `--strict` is what makes one
    non-zero, for CI.
    A gate whose design a warning describes names that warning's code in its own `accept_warnings`.
    The warning is then printed as accepted, and `--strict` does not count it.

    `--command` and `--path` answer the other question, "does it say
    what I think it says", by evaluating the guardrail against evidence you
    supply at each moment a real session would offer it: one PreToolUse call
    per command or path, then the Stop event with all of them together. A
    gate firing there is the answer, not a failure, so it does not change the
    exit status.

    See https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md.
    """
    root = _hook_find_repo_root(Path.cwd())
    if root is None:
        raise click.ClickException("Not inside a Git repository.")
    if repo_only and guardrail_file_option is not None:
        raise click.UsageError("--repo-only and --guardrail-file cannot be combined.")

    if guardrail_file_option is not None:
        if not guardrail_file_option.is_file():
            raise click.ClickException(
                f"No guardrail file at {guardrail_file_option}. `otari guardrails generate` starts one."
            )
        files = [GuardrailFile(guardrail_file_option, _guardrail_file_origin(guardrail_file_option, root))]
    else:
        files = _hook_guardrail_files(root, repo_only=repo_only)
        if not files:
            where = "" if repo_only else f", and nothing in {GuardrailOrigin.USER.directory}"
            raise click.ClickException(
                _guardrail_moved_notice(root)
                or (
                    f"No guardrail in {root}: no {GUARDRAIL_FILE}, nothing under {GUARDRAIL_DIR}/{where}. "
                    "`otari hook setup` starts one."
                )
            )

    try:
        guardrail = _hook_load_guardrail(files, root)
    except (GuardrailReadError, PolicyError) as exc:
        raise click.ClickException(str(exc)) from exc
    target = guardrail.name if guardrail_file_option is None else str(guardrail_file_option)
    spec = guardrail.spec
    origins = guardrail.origins
    # The tree can only answer for a gate written for this repo. A user-level gate is written for every repo,
    # so a glob there that matches nothing here is not a finding. `--guardrail-file` names one file and one tree,
    # which is the author asserting that these should match here.
    tree_gate_ids = (
        None
        if guardrail_file_option is not None
        else {gate_id for gate_id, origin in origins.items() if origin is GuardrailOrigin.REPO}
    )
    findings = validate_policy(
        spec,
        judge_gate_limit=max_judges,
        verifier_gate_limit=_HOOK_CHECK_MAX_GATES_PER_RUN,
        probe_verifier=lambda gate: _guardrails_probe_verifier(root, gate.verifier, origins[gate.id]),
        repo_files=_hook_repo_files(root),
        tree_gate_ids=tree_gate_ids,
    )
    # `policy_id` is the composed set's own name where several files compose,
    # which is `target` again; one file declares its own, worth showing.
    declared = "" if spec.policy_id == guardrail.name else f" {spec.policy_id},"
    composed = f" composed from {len(files)} files," if len(files) > 1 else ""
    click.echo(f"{target}:{declared}{composed} {len(spec.gates)} gate(s), schema {spec.schema_version}.")
    if GuardrailOrigin.USER in origins.values():
        for origin in GuardrailOrigin:
            gate_ids = [gate.id for gate in spec.gates if origins[gate.id] is origin]
            if gate_ids:
                click.echo(f"  from {origin.directory}: {', '.join(gate_ids)}")
    for finding in findings:
        in_file = spec.gate_sources.get(finding.gate_id or "")
        where = f"{finding.gate_id}{f' ({in_file})' if in_file else ''}: " if finding.gate_id is not None else ""
        code = f"[{finding.code.value}]" if finding.code is not None else ""
        if finding.accepted:
            click.echo(f"  accepted{code}: {where}{finding.message}")
        else:
            click.secho(
                f"  {finding.severity}{code}: {where}{finding.message}",
                fg="red" if finding.severity == "error" else "yellow",
            )
    errors = sum(1 for finding in findings if finding.severity == "error")
    accepted = sum(1 for finding in findings if finding.accepted)
    warnings = len(findings) - errors - accepted
    accepted_count = f", {accepted} accepted" if accepted else ""
    click.echo(f"{errors} error(s), {warnings} warning(s){accepted_count}.")

    for command in dry_run_commands:
        _guardrails_dry_run(
            spec,
            _DryRunMoment(
                heading=f"PreToolUse, Bash: {command}",
                paths=[],
                path_source="pre_tool_use.command",
                commands=[command],
                command_scope="call",
            ),
            judge_gate_limit=max_judges,
        )
    checks_reads = _policy_checks_reads(spec)
    dry_run_targets = [_guardrails_repo_relative(root, path) for path in dry_run_paths]
    for edit_target, working_tree in dry_run_targets:
        _guardrails_dry_run(
            spec,
            _DryRunMoment(
                heading=f"PreToolUse, Edit/Write: {edit_target}",
                paths=[edit_target],
                path_source="pre_tool_use.edit_target",
                commands=[],
                command_scope="call",
            ),
            judge_gate_limit=max_judges,
        )
        # Conditional, unlike the Edit/Write moment above, so a guardrail with
        # no read gate prints exactly what it printed before this moment
        # existed. A path is dry-run at every moment its own guardrail can
        # actually see it, and for a guardrail with no read gate that is not
        # one of them.
        if checks_reads:
            _guardrails_dry_run(
                spec,
                _DryRunMoment(
                    heading=f"PreToolUse, Read: {edit_target}",
                    paths=[edit_target],
                    path_source="pre_tool_use.read_target",
                    commands=[],
                    command_scope="call",
                ),
                judge_gate_limit=max_judges,
            )
    if dry_run_commands or dry_run_paths:
        _guardrails_dry_run(
            spec,
            _DryRunMoment(
                heading=(
                    f"Stop, the finished turn: {len(dry_run_targets)} changed path(s), "
                    f"{len(dry_run_commands)} command(s)"
                ),
                paths=[working_tree for _edit_target, working_tree in dry_run_targets],
                path_source="stop.working_tree",
                commands=list(dry_run_commands),
                command_scope="session",
            ),
            judge_gate_limit=max_judges,
        )

    if errors or (strict and warnings):
        raise SystemExit(1)


class _CheckedGateType(Enum):
    """Each member is a gate type that `otari guardrails check` can run against a change.

    Each value is the gate's own `type`.
    """

    JUDGE = "judge"
    PATH = "path"
    VERIFIER = "verifier"


# The label for a gate that a change gives nothing to run against, in place of an outcome.
_CANNOT_RUN = "cannot run"

# Wide enough for every label a check prints, so every gate ID starts in the same column.
# A check counts the gates that do not apply rather than printing them.
_CHECK_LABEL_WIDTH = max(
    len(_CANNOT_RUN), *(len(outcome.value) for outcome in Outcome if outcome is not Outcome.NOT_APPLICABLE)
)

# Every Git call a check makes reads local objects, so this bounds a stuck process rather than a slow one.
_GUARDRAILS_GIT_TIMEOUT_SECONDS = 30


def _parse_checked_types(
    ctx: click.Context, param: click.Parameter, value: tuple[str, ...]
) -> frozenset[_CheckedGateType]:
    """Parse `--type`: the gate types to run, every runnable type when none is named."""
    return frozenset(_CheckedGateType(name) for name in value) or frozenset(_CheckedGateType)


def _parse_revision(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    """Refuse a revision that Git would read as an option."""
    if value is not None and value.startswith("-"):
        raise click.BadParameter(f"must name a commit, not an option (got {value!r}).")
    return value


def _guardrails_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run one Git command in `repo_root`, or raise a `ClickException` when Git cannot run at all.

    A non-zero exit is returned rather than raised, so the caller says what it means.
    """
    try:
        return subprocess.run(  # noqa: S603 - fixed program, no shell, explicit cwd
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GUARDRAILS_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise click.ClickException(f"`git {args[0]}` could not run ({exc}).") from exc


def _guardrails_commit(repo_root: Path, revision: str, option: str) -> str:
    """Return the full SHA of the commit `revision` names, or raise a `ClickException` naming `option`."""
    result = _guardrails_git(repo_root, "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}")
    if result.returncode != 0:
        raise click.ClickException(f"{option} {revision!r} names no commit in {repo_root}.")
    return result.stdout.strip()


def _guardrails_check_range(repo_root: Path, base: str, head: str | None) -> _DiffRange:
    """Return the change since `head`, or else HEAD, left `base`.

    The change starts at the merge base of the two.
    It ends at `head`, or at the working tree when `head` is None.
    A commit that reached `base` after the branch left it is not part of the change.
    """
    head_commit = None if head is None else _guardrails_commit(repo_root, head, "--head")
    base_commit = _guardrails_commit(repo_root, base, "--base")
    result = _guardrails_git(repo_root, "merge-base", base_commit, head_commit or "HEAD")
    if result.returncode != 0:
        raise click.ClickException(
            f"--base {base!r} shares no history with {head or 'HEAD'} in this clone. "
            "Fetch the history both share, which a CI checkout needs in full."
        )
    return _DiffRange(result.stdout.strip(), head_commit)


def _guardrails_changed_paths(repo_root: Path, diff_range: _DiffRange) -> list[str]:
    """Return every path the change touches, deleted and untracked ones included.

    A rename counts as both of its paths, so a gate over either one sees it.
    """
    result = _guardrails_git(repo_root, "diff", "--name-only", "--no-renames", "-z", *diff_range.git_diff_args())
    if result.returncode != 0:
        raise click.ClickException(f"Could not list the changed paths: {result.stderr.strip()[:500]}")
    paths = [path for path in result.stdout.split("\0") if path]
    if diff_range.head is None:
        untracked = _hook_untracked_paths(repo_root)
        if untracked is None:
            raise click.ClickException(f"Could not list the untracked files in {repo_root}.")
        paths.extend(untracked)
    return list(dict.fromkeys(paths))


def _echo_check_result(gate: GateSpec, result: GateResult, unable_reason: str | None = None) -> None:
    """Print one gate's outcome, or why it cannot run, then why it did not pass and the detail behind it."""
    label = _CANNOT_RUN if unable_reason is not None else result.outcome.value
    color = None
    if unable_reason is not None:
        color = "yellow"
    elif result.outcome is not Outcome.PASS:
        color = "red" if gate.enforcement == "required" else "yellow"
    click.secho(
        f"  {label:<{_CHECK_LABEL_WIDTH}}  {gate.id} ({gate.type}, {gate.enforcement}){_declared_in(result)}",
        fg=color,
    )
    indent = " " * (_CHECK_LABEL_WIDTH + 4)
    if unable_reason is not None:
        click.echo(f"{indent}{unable_reason}")
    elif result.outcome is not Outcome.PASS:
        click.echo(f"{indent}{result.message}")
        for line in (result.detail or "").splitlines():
            click.echo(f"{indent}  {line}")


class _CheckReportEntry(NamedTuple):
    gate: GateSpec
    result: GateResult
    unable_reason: str | None = None


def _collect_check_report(
    spec: PolicySpec, results: tuple[GateResult, ...], gate_types: frozenset[_CheckedGateType], head: str | None
) -> tuple[list[_CheckReportEntry], list[str], list[str], int, list[str]]:
    """Collect the selected gate results once for text and JSON reports."""
    selected = {gate_type.value for gate_type in gate_types}
    lists_command_gates = gate_types == frozenset(_CheckedGateType)
    results_by_id = {result.gate_id: result for result in results}
    entries: list[_CheckReportEntry] = []
    failed_required: list[str] = []
    failed_advisory: list[str] = []
    not_applicable = 0
    unable: list[str] = []
    for gate in spec.gates:
        if isinstance(gate, CommandGate | CommandIfChangedGate):
            if lists_command_gates:
                result = GateResult(
                    gate_id=gate.id,
                    enforcement=gate.enforcement,
                    outcome=Outcome.NOT_APPLICABLE,
                    message="",
                    source=spec.gate_sources.get(gate.id),
                )
                reason = "A command or command_if_changed gate cannot run against a change, which carries no commands."
                entries.append(_CheckReportEntry(gate, result, reason))
                unable.append(gate.id)
            continue
        if gate.type not in selected:
            continue
        result = results_by_id[gate.id]
        if isinstance(gate, VerifierGate) and head is not None:
            entries.append(
                _CheckReportEntry(
                    gate,
                    result,
                    "A verifier inspects the working tree, and --head names a commit.",
                )
            )
            continue
        entries.append(_CheckReportEntry(gate, result))
        if result.outcome is Outcome.NOT_APPLICABLE:
            not_applicable += 1
            continue
        if result.outcome.is_blocking:
            (failed_required if gate.enforcement == "required" else failed_advisory).append(gate.id)
    return entries, failed_required, failed_advisory, not_applicable, unable


def _echo_check_report(
    spec: PolicySpec, results: tuple[GateResult, ...], gate_types: frozenset[_CheckedGateType], head: str | None
) -> bool:
    """Print each selected gate's result and a summary, and return whether a required gate did not pass.

    A gate that cannot run against this change is reported as such, and never counts as a failure.
    The command gates are listed only when `gate_types` does not narrow the run.
    """
    entries, failed_required, failed_advisory, not_applicable, unable = _collect_check_report(
        spec, results, gate_types, head
    )
    for entry in entries:
        if entry.unable_reason is None and entry.result.outcome is Outcome.NOT_APPLICABLE:
            continue
        if entry.unable_reason is not None:
            _echo_check_result(entry.gate, entry.result, entry.unable_reason)
        else:
            _echo_check_result(entry.gate, entry.result)

    if not_applicable:
        click.echo(f"  {not_applicable} gate(s) do not apply to this change.")
    if unable:
        click.echo(
            f"  {len(unable)} command or command_if_changed gate(s) cannot run against a change, "
            f"which carries no commands: {', '.join(unable)}."
        )
    click.echo()
    click.echo(
        f"{len(failed_required)} required gate(s) did not pass, {len(failed_advisory)} advisory gate(s) did not pass."
    )
    return bool(failed_required)


def _echo_json_check_report(
    spec: PolicySpec, results: tuple[GateResult, ...], gate_types: frozenset[_CheckedGateType], head: str | None
) -> bool:
    """Print a stable machine-readable check report and return its process status."""
    entries, failed_required, _, _, _ = _collect_check_report(spec, results, gate_types, head)
    report = {
        "gates": [
            {
                "id": entry.gate.id,
                "type": entry.gate.type,
                "enforcement": entry.gate.enforcement,
                "outcome": "not_applicable" if entry.unable_reason is not None else entry.result.outcome.value,
                "message": entry.unable_reason or entry.result.message or None,
                "detail": None if entry.unable_reason is not None else entry.result.detail,
                "source": entry.result.source,
            }
            for entry in entries
        ],
        "exit_status": int(bool(failed_required)),
    }
    click.echo(json.dumps(report, ensure_ascii=False, indent=2))
    return bool(failed_required)


@guardrails.command(name="check")
@click.option(
    "--base",
    default="HEAD",
    show_default=True,
    callback=_parse_revision,
    help="Check the change since this commit, measured from where the checked commit left it.",
)
@click.option(
    "--head",
    default=None,
    callback=_parse_revision,
    help=(
        "Check the change up to this commit, read from Git alone, instead of up to the working tree. "
        "Verifier gates inspect the working tree, so they cannot run with it."
    ),
)
@click.option(
    "--type",
    "gate_types",
    type=click.Choice([gate_type.value for gate_type in _CheckedGateType]),
    multiple=True,
    callback=_parse_checked_types,
    help=(
        "Run only gates of this type. Repeatable. Defaults to every type a change can run, "
        "and then also lists the command gates that cannot run."
    ),
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"]),
    default="text",
    show_default=True,
    help="Report results as human-readable text or stable JSON.",
)
@click.option(
    "--guardrails-from",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help=(
        "Read the guardrail files and verifier scripts from this checkout instead of the one being checked, "
        "so a change cannot alter the gates that check it."
    ),
)
@click.option(
    "--judge-model",
    envvar="OTARI_HOOK_JUDGE_MODEL",
    default=None,
    help=(
        f"Model a judge gate's call uses. Defaults to {_HOOK_JUDGE_DEFAULT_MODEL!r} for claude, "
        f"{_HOOK_PI_JUDGE_DEFAULT_MODEL!r} through Otari for pi (billed to the pi-otari extension's Otari key), "
        "and Codex's own default for codex."
    ),
)
@click.option(
    "--judge-cli",
    envvar="OTARI_HOOK_JUDGE_CLI",
    default=None,
    callback=_parse_judge_cli,
    help=(
        "Comma-separated, ordered judge CLI backends to try (claude, codex, pi). "
        "A gate's own judge_cli overrides this. Defaults to claude."
    ),
)
@_max_judges_option
def guardrails_check(
    base: str,
    head: str | None,
    gate_types: frozenset[_CheckedGateType],
    output_format: str,
    guardrails_from: Path | None,
    judge_model: str | None,
    judge_cli: tuple[str, ...] | None,
    max_judges: int,
) -> None:
    """Run this repo's gates against a change, the way a CI job checks a pull request.

    The change runs from where the checked commit left `--base` to `--head`.
    Without `--head` it runs to the working tree.
    Every gate sees the paths it touches as `stop.working_tree` evidence.

    `path` and `verifier` gates run, and a `required` one that does not pass exits 1.
    A verifier runs with the checked repo as its working directory, so it inspects the change.
    `judge` gates run where a judge CLI is installed and signed in.
    They are advisory, so a finding never changes the exit status.
    `command` and `command_if_changed` gates read the commands a session ran.
    A change carries no commands, so they are reported as unable to run.

    It reads the repo's own guardrail only.
    The files in `~/.otari/` belong to one person, and a check reads the same on every machine.

    See https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md.
    """
    root = _hook_find_repo_root(Path.cwd())
    if root is None:
        raise click.ClickException("Not inside a Git repository.")
    narrowed = gate_types != frozenset(_CheckedGateType)
    if head is not None and narrowed and _CheckedGateType.VERIFIER in gate_types:
        raise click.UsageError("--type verifier cannot run with --head, because a verifier inspects the working tree.")

    guardrail_root = guardrails_from.resolve() if guardrails_from is not None else root
    files = [GuardrailFile(path, GuardrailOrigin.REPO) for path in _hook_discover_guardrail_files(guardrail_root)]
    if not files:
        raise click.ClickException(
            _guardrail_moved_notice(guardrail_root)
            or f"No guardrail in {guardrail_root}: no {GUARDRAIL_FILE}, nothing under {GUARDRAIL_DIR}/."
        )
    try:
        guardrail = _hook_load_guardrail(files, guardrail_root)
    except (GuardrailReadError, PolicyError) as exc:
        raise click.ClickException(str(exc)) from exc
    spec = guardrail.spec

    diff_range = _guardrails_check_range(root, base, head)
    paths = _guardrails_changed_paths(root, diff_range)
    judge_results = None
    if _CheckedGateType.JUDGE in gate_types:
        judge_results = _hook_collect_judge_verdicts(
            spec,
            _JudgedChange(repo_root=root, changed_paths=paths, diff_range=diff_range),
            _JudgeSettings(model=judge_model, cli_override=judge_cli, max_gates=max_judges),
        )
    check_results = None
    if _CheckedGateType.VERIFIER in gate_types and head is None:
        check_results = _hook_collect_check_verdicts(
            spec, root, paths, _verifier_scopes(guardrail.origins, guardrail_root)
        )
    try:
        check = check_policy(
            spec,
            paths=paths,
            commands=[],
            path_source="stop.working_tree",
            judge_results=judge_results,
            check_results=check_results,
        )
    except PolicyCheckError as exc:
        raise click.ClickException(str(exc)) from exc

    if output_format == "text":
        source = "" if guardrails_from is None else f" from {guardrails_from}"
        click.echo(f"{guardrail.name}{source}: {len(spec.gates)} gate(s), schema {spec.schema_version}.")
        click.echo(
            f"{len(paths)} changed path(s) since {base} (merge base {diff_range.base[:12]}), "
            f"up to {head or 'the working tree'}."
        )
        click.echo()
        blocked = _echo_check_report(spec, check.results, gate_types, head)
    else:
        blocked = _echo_json_check_report(spec, check.results, gate_types, head)
    if blocked:
        raise SystemExit(1)
