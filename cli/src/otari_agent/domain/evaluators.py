"""Evidence the caller could not supply is `None`, never an empty collection, which an evaluator
cannot tell from nothing changed.
"""

from __future__ import annotations

import functools
import re
import shlex
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass

from otari_agent.domain.types import (
    CheckEvidence,
    CommandEvidence,
    CommandGate,
    CommandIfChangedGate,
    GateResult,
    JudgeEvidence,
    JudgeGate,
    Outcome,
    PathEvidence,
    PathGate,
    VerifierGate,
)

# Separators count only as whole tokens, which `_normalize_separators` guarantees; subshell
# parentheses count too; domain/validation.py shares this set.
COMMAND_SEPARATORS = frozenset({"&&", "||", ";", "|", "&", "(", ")"})

# Bash metacharacters end a word, so a `#` or separator right after one still counts.
_METACHARACTERS = frozenset("|&;()<>")

# Longest first so "&&" is never read as two "&"; a case arm's ";;" pads into separators and an
# empty segment, which is dropped.
_PADDED_OPERATORS = ("&&", "||", ";", "|", "&", "(", ")")

_SEPARATOR_SCAN = re.compile(r"[\n|&;()]")

# No quote awareness: the fallback for commands shlex could not parse, which is already degraded.
_BLIND_SEPARATOR_PAD = re.compile(r"&&|\|\||;|\||(?<![<>])&(?!>)|\(|\)")

_NO_REDIRECTION_OPENERS = (("$((", "))"), ("((", "))"), ("$[", "]"), ("${", "}"), ("=(", ")"))

_PAIR_CHARACTERS = frozenset("$(=[)]}")

_SUBSTITUTION_CHARACTERS = frozenset("$<>()")

# The characters a backslash escapes inside double quotes, where it is otherwise literal.
_ESCAPED_IN_DOUBLE_QUOTES = frozenset('$`"\\\n')


def _basename(token: str) -> str:
    """`rsplit` on a token ending in `/` (a bare `/usr/bin/`) would yield an empty string, hence the
    `or token` fallback.
    """
    return token.rsplit("/", 1)[-1] or token


def _segment_matches(pattern: str, text: str) -> bool:
    """Chunks are found with `str.find`, never searching backward, so cost is O(len(pattern) +
    len(text)) however many `*` the pattern has.
    """
    chunks = pattern.split("*")
    if len(chunks) == 1:
        return pattern == text

    first, *middle, last = chunks
    if first and not text.startswith(first):
        return False
    if last and not text.endswith(last):
        return False

    # If reserving `first` and `last` leaves no room, no arrangement exists even for empty chunks,
    # so check length before `find`.
    start, end = len(first), len(text) - len(last)
    if start > end:
        return False

    position = start
    for chunk in middle:
        if not chunk:
            continue
        found = text.find(chunk, position, end)
        if found == -1:
            return False
        position = found + len(chunk)
    return True


def _segments_match(pattern_segments: list[str], path_segments: list[str]) -> bool:
    """Non-recursive: domain/policy.py allows one standalone `**` per glob, so it is found with
    `.index()` and no other split point is tried.
    """
    if "**" not in pattern_segments:
        return len(pattern_segments) == len(path_segments) and all(
            _segment_matches(p, s) for p, s in zip(pattern_segments, path_segments)
        )

    star_index = pattern_segments.index("**")
    before, after = pattern_segments[:star_index], pattern_segments[star_index + 1 :]
    # `**` must consume at least one segment: a bare directory is never a changed path in Git's
    # output.
    if len(path_segments) < len(before) + len(after) + 1:
        return False
    head = path_segments[: len(before)]
    tail = path_segments[len(path_segments) - len(after) :] if after else []
    return all(_segment_matches(p, s) for p, s in zip(before, head)) and all(
        _segment_matches(p, s) for p, s in zip(after, tail)
    )


def _matches_any(path: str, patterns: tuple[str, ...]) -> str | None:
    path_segments = path.split("/")
    for pattern in patterns:
        if _segments_match(pattern.split("/"), path_segments):
            return pattern
    return None


def any_path_matches(patterns: tuple[str, ...], paths: tuple[str, ...]) -> bool:
    return any(_matches_any(path, patterns) is not None for path in paths)


@functools.lru_cache(maxsize=1024)
def is_path_glob_token(token: str) -> bool:
    """Such a token is matched against a command token as a path, so `**/.env` catches `./.env`,
    `config/.env` and `/abs/.env`.
    """
    return "**" in token.split("/")


def _token_matches(phrase_token: str, token: str) -> bool:
    if is_path_glob_token(phrase_token):
        return _matches_any(token, (phrase_token,)) is not None
    return phrase_token == token


def matched_changed_paths(patterns: tuple[str, ...], changed_paths: tuple[str, ...]) -> tuple[str, ...]:
    """Shared with `evaluate_judge`'s `when_changed` check and `hook.py`'s local judge filtering so
    paths match the same grammar everywhere.
    """
    return tuple(sorted(path for path in changed_paths if _matches_any(path, patterns) is not None))


@dataclass(frozen=True, slots=True)
class _Heredoc:
    """`strips_tabs` is true for `<<-`; `joins_lines` for an unquoted delimiter, where Bash joins a
    body line ending in a backslash to the next.
    """

    delimiter: str
    strips_tabs: bool
    joins_lines: bool


class _NoRedirectionPairs:
    """Inside these pairs Bash reads `<<` as a shift, not a heredoc; a pair that never closes stays
    open, so no later `<<` opens one.
    """

    def __init__(self) -> None:
        self._closers: list[str] = []

    @property
    def depth(self) -> int:
        return len(self._closers)

    def advance(self, command: str, index: int, at_word_start: bool) -> int:
        if self._closers and command.startswith(self._closers[-1], index):
            return len(self._closers.pop())
        for opener, closer in _NO_REDIRECTION_OPENERS:
            if command.startswith(opener, index):
                self._closers.append(closer)
                return len(opener)
        if command[index] == "[" and not at_word_start:
            self._closers.append("]")
            return 1
        if command[index] == "(" and self._closers:
            self._closers.append(")")
            return 1
        return 0


class _Substitutions:
    """The `)` closing a substitution does not end its word but one closing a subshell does, so
    subshells inside substitutions are tracked.
    """

    def __init__(self) -> None:
        self._open: list[bool] = []

    @property
    def depth(self) -> int:
        return len(self._open)

    def advance(self, command: str, index: int) -> tuple[int, bool]:
        char = command[index]
        if char in "$<>" and command.startswith("(", index + 1):
            self._open.append(True)
            return 2, True
        if not self._open:
            return 0, False
        if char == "(":
            self._open.append(False)
            return 1, True
        if char == ")":
            return 1, not self._open.pop()
        return 0, False


def _read_heredoc_operator(command: str, index: int) -> tuple[_Heredoc, int] | None:
    """Returns None when the delimiter uses `$` or a backtick outside single quotes, which this
    reader does not model; `index` must not begin `<<<`.
    """
    position = index + 2
    strips_tabs = command.startswith("-", position)
    if strips_tabs:
        position += 1
    while position < len(command) and command[position] in " \t":
        position += 1
    word_start = position
    delimiter: list[str] = []
    quote: str | None = None
    quoted = False
    while position < len(command):
        char = command[position]
        if quote == "'":
            if char == "'":
                quote = None
            else:
                delimiter.append(char)
        elif char in "$`":
            return None
        elif quote == '"':
            if char == '"':
                quote = None
            elif char == "\\" and command[position + 1 : position + 2] in _ESCAPED_IN_DOUBLE_QUOTES:
                position += 1
                delimiter.append(command[position])
            else:
                delimiter.append(char)
        elif char in "'\"":
            quote = char
            quoted = True
        elif char == "\\" and position + 1 < len(command):
            position += 1
            quoted = True
            delimiter.append(command[position])
        elif char.isspace() or char in _METACHARACTERS:
            break
        else:
            delimiter.append(char)
        position += 1
    if quote is not None or position == word_start:
        return None
    return _Heredoc("".join(delimiter), strips_tabs, joins_lines=not quoted), position


class _HeredocTerminators:
    def __init__(self, command: str) -> None:
        self._command = command
        self._line_starts: dict[str, list[int]] = {}
        self._tab_stripped_line_starts: dict[str, list[int]] = {}
        self._continuations: list[int] = []
        position = 0
        for line in command.split("\n"):
            self._line_starts.setdefault(line, []).append(position)
            self._tab_stripped_line_starts.setdefault(line.lstrip("\t"), []).append(position)
            if line.endswith("\\"):
                self._continuations.append(position + len(line))
            position += len(line) + 1

    def bodies_end(self, start: int, heredocs: Sequence[_Heredoc]) -> tuple[int, list[_Heredoc]]:
        """A body Bash would join across a line continuation has no certain terminator line, so it
        stays command text.
        """
        position = start
        closed: list[_Heredoc] = []
        for heredoc in heredocs:
            body_end = self._body_end(heredoc, position)
            if body_end is None:
                return position, closed
            closed.append(heredoc)
            position = body_end
        return position, closed

    def _body_end(self, heredoc: _Heredoc, start: int) -> int | None:
        line_starts = (self._tab_stripped_line_starts if heredoc.strips_tabs else self._line_starts).get(
            heredoc.delimiter, []
        )
        found = bisect_left(line_starts, start)
        if found == len(line_starts):
            return None
        terminator_start = line_starts[found]
        if heredoc.joins_lines and bisect_left(self._continuations, start) < bisect_left(
            self._continuations, terminator_start
        ):
            return None
        line_end = self._command.find("\n", terminator_start)
        return len(self._command) if line_end == -1 else line_end + 1


def _strip_comments_and_heredoc_bodies(command: str, *, keep_heredoc_terminators: bool = False) -> str:
    """`shlex` `comments=True` is not used because it starts a comment at any `#`, mid-word
    included.
    """
    quote: str | None = None
    at_word_start = True
    escaped = False
    pending_heredocs: list[_Heredoc] = []
    terminators: _HeredocTerminators | None = None
    pairs = _NoRedirectionPairs()
    substitutions = _Substitutions()
    # A `$( )` inside double quotes is read as unquoted text of its own, and the string goes on once
    # both depths are back to what they were before it.
    interrupted_strings: list[tuple[int, int]] = []
    result: list[str] = []
    index = 0
    length = len(command)
    while index < length:
        char = command[index]
        if escaped:
            escaped = False
            result.append(char)
            index += 1
            continue
        if quote == "'":
            # Nothing is special inside single quotes, not even backslash.
            result.append(char)
            if char == "'":
                quote = None
            index += 1
            continue
        if quote is None and char == "$" and command[index + 1 : index + 2] == "'":
            result.append("'")
            index += 2
            at_word_start = False
            while index < length:
                inner = command[index]
                if inner == "\\" and index + 1 < length:
                    escaped_char = command[index + 1]
                    result.append("'\\''" if escaped_char == "'" else escaped_char)
                    index += 2
                    continue
                if inner == "'":
                    result.append("'")
                    index += 1
                    break
                result.append(inner)
                index += 1
            continue
        if char == "\\":
            escaped = True
            at_word_start = False
            result.append(char)
            index += 1
            continue
        if quote == '"' and command.startswith("$(", index):
            interrupted_strings.append((pairs.depth, substitutions.depth))
            quote = None
        elif quote == '"':
            result.append(char)
            if char == '"':
                quote = None
            index += 1
            continue
        if char in "'\"":
            quote = char
            at_word_start = False
            result.append(char)
            index += 1
            continue
        if char == "#" and at_word_start:
            newline_index = command.find("\n", index)
            if newline_index == -1:
                break
            index = newline_index
            continue
        if char == "\n":
            result.append(char)
            index += 1
            if pending_heredocs:
                if terminators is None:
                    terminators = _HeredocTerminators(command)
                index, closed = terminators.bodies_end(index, pending_heredocs)
                if keep_heredoc_terminators:
                    result.extend(f"{closed_heredoc.delimiter}\n" for closed_heredoc in closed)
                pending_heredocs = []
            at_word_start = True
            continue
        if char in _PAIR_CHARACTERS and (pair_length := pairs.advance(command, index, at_word_start)):
            result.append(command[index : index + pair_length])
            index += pair_length
            # Only an opening parenthesis ends a word, so `$((1))#x` stays one word, as in Bash.
            at_word_start = command[index - 1] == "("
            if interrupted_strings and interrupted_strings[-1] == (pairs.depth, substitutions.depth):
                interrupted_strings.pop()
                quote, at_word_start = '"', False
            continue
        if char in _SUBSTITUTION_CHARACTERS and not pairs.depth:
            substitution_length, at_word_start_after = substitutions.advance(command, index)
            if substitution_length:
                result.append(command[index : index + substitution_length])
                index += substitution_length
                at_word_start = at_word_start_after
                if interrupted_strings and interrupted_strings[-1] == (pairs.depth, substitutions.depth):
                    interrupted_strings.pop()
                    quote, at_word_start = '"', False
                continue
        if char == "<" and command.startswith("<<", index):
            is_here_string = command.startswith("<<<", index)
            opened = None if is_here_string or pairs.depth else _read_heredoc_operator(command, index)
            if opened is None:
                operator_length = 3 if is_here_string else 2
                result.append(command[index : index + operator_length])
                index += operator_length
                at_word_start = True
                continue
            heredoc, word_end = opened
            pending_heredocs.append(heredoc)
            result.append(command[index:word_end])
            index = word_end
            at_word_start = False
            continue
        at_word_start = char.isspace() or char in _METACHARACTERS
        result.append(char)
        index += 1
    return "".join(result)


def strip_heredoc_bodies(command: str) -> str:
    if "<<" not in command:
        return command
    return _strip_comments_and_heredoc_bodies(command, keep_heredoc_terminators=True)


def _operator_at(command: str, index: int) -> str | None:
    if command[index] == "&" and (command[index - 1 : index] in ("<", ">") or command[index + 1 : index + 2] == ">"):
        return None  # Part of a redirect (2>&1, &>out), not a separator.
    return next((operator for operator in _PADDED_OPERATORS if command.startswith(operator, index)), None)


def _normalize_separators(command: str) -> str:
    """`_command_segments` needs a separator as a whole token, which shlex isolates only with
    surrounding whitespace, so `npm install;` matched no phrase.
    """
    if not _SEPARATOR_SCAN.search(command):
        return command
    quote: str | None = None
    result: list[str] = []
    index = 0
    length = len(command)
    while index < length:
        char = command[index]
        if quote == "'":
            result.append(char)
            if char == "'":
                quote = None
            index += 1
            continue
        if char == "\\":
            if command[index + 1 : index + 2] == "\n":
                index += 2
                continue
            if index + 1 < length:
                result.append(char)
                result.append(command[index + 1])
                index += 2
                continue
            result.append(char)
            index += 1
            continue
        if quote == '"':
            result.append(char)
            if char == '"':
                quote = None
            index += 1
            continue
        if char in "'\"":
            quote = char
            result.append(char)
            index += 1
            continue
        if char == "\n":
            result.append(" ; ")
            index += 1
            continue
        operator = _operator_at(command, index)
        if operator is not None:
            result.append(f" {operator} ")
            index += len(operator)
            continue
        result.append(char)
        index += 1
    return "".join(result)


def _command_segments(command: str) -> list[list[str]]:
    """A command shlex cannot tokenize falls back to a whitespace split, degraded but still finding
    bare-word phrases; `unknown` would block every such call.
    """
    stripped = _strip_comments_and_heredoc_bodies(command)
    try:
        tokens = shlex.split(_normalize_separators(stripped), posix=True)
    except ValueError:
        # Strip a line continuation first, or the newline after it splits one continued line into
        # two segments.
        tokens = _BLIND_SEPARATOR_PAD.sub(
            lambda match: f" {match.group()} ", stripped.replace("\\\n", "").replace("\n", " ; ")
        ).split()

    segments: list[list[str]] = [[]]
    for token in tokens:
        if token in COMMAND_SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(token)
    return [segment for segment in segments if segment]


def tokenize_phrase(phrase: str) -> list[str]:
    """Shared by evaluation, parse-time validation and the route's cost estimate; raises
    `ValueError` on an unbalanced quote outside a comment.
    """
    return shlex.split(_strip_comments_and_heredoc_bodies(phrase), posix=True)


def tokenize_phrase_with_separators(phrase: str) -> list[str]:
    """Unlike `tokenize_phrase`, separators are isolated so `npm install;` yields a `;` token, and
    quotes are respected.
    """
    return shlex.split(_normalize_separators(_strip_comments_and_heredoc_bodies(phrase)), posix=True)


def tokenize_phrases(phrases: tuple[str, ...]) -> dict[str, list[str]]:
    return {phrase: tokenize_phrase(phrase) for phrase in phrases}


def tokenize_commands(commands: tuple[str, ...]) -> dict[str, list[list[str]]]:
    """Tokenizing per gate would multiply shlex's per-character cost (~100-350ns/char) by the gate
    count, measured at seconds of blocking.
    """
    return {command: _command_segments(command) for command in commands}


def _cached_segments(command: str, segment_cache: dict[str, list[list[str]]]) -> list[list[str]]:
    segments = segment_cache.get(command)
    return segments if segments is not None else _command_segments(command)


# git's global options sit between `git` and the subcommand; some take the next word as value, and
# `=value` is read by its option prefix.
_GIT_OPTIONS_WITH_VALUE = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--attr-source"}
)
_GIT_OPTION_VALUE_PREFIXES = (
    "--git-dir=",
    "--work-tree=",
    "--namespace=",
    "--config-env=",
    "--attr-source=",
    "--exec-path=",
)
_GIT_FLAGS = frozenset(
    {
        "-p",
        "--paginate",
        "-P",
        "--no-pager",
        "--bare",
        "--no-replace-objects",
        "--no-lazy-fetch",
        "--no-optional-locks",
        "--no-advice",
        "--literal-pathspecs",
        "--glob-pathspecs",
        "--noglob-pathspecs",
        "--icase-pathspecs",
    }
)


def _without_git_global_options(segment: list[str]) -> list[str] | None:
    """`git -C repo reset --hard` is the same command to a phrase; None when git would stop before a
    subcommand (`--version`, unknown option).
    """
    if _basename(segment[0]) != "git":
        return None
    position = 1
    while position < len(segment):
        token = segment[position]
        if token in _GIT_OPTIONS_WITH_VALUE:
            position += 2
        elif token in _GIT_FLAGS or token.startswith(_GIT_OPTION_VALUE_PREFIXES):
            position += 1
        else:
            break
    if position == 1 or position >= len(segment) or segment[position].startswith("-"):
        return None
    return [segment[0], *segment[position:]]


def _contains_subsequence(segment: list[str], phrase: list[str]) -> bool:
    """The executable at `segment[0]` is compared to `phrase[0]` by basename, so `/usr/bin/npm
    install` matches `npm install`; elsewhere literally.
    """
    if _contains_run(segment, phrase):
        return True
    without_options = _without_git_global_options(segment) if segment else None
    return without_options is not None and _contains_run(without_options, phrase)


def _contains_run(segment: list[str], phrase: list[str]) -> bool:
    if not phrase or len(phrase) > len(segment):
        return False
    for start in range(len(segment) - len(phrase) + 1):
        if start == 0 and not is_path_glob_token(phrase[0]):
            head_matches = _basename(segment[0]) == _basename(phrase[0])
        else:
            head_matches = _token_matches(phrase[0], segment[start])
        if head_matches and all(
            _token_matches(expected, actual)
            for expected, actual in zip(phrase[1:], segment[start + 1 : start + len(phrase)], strict=True)
        ):
            return True
    return False


def evaluate_command(
    gate: CommandGate,
    evidence: CommandEvidence | None,
    *,
    segment_cache: dict[str, list[list[str]]] | None = None,
    phrase_cache: dict[str, list[str]] | None = None,
) -> GateResult:
    """Callers evaluating several command gates on the same evidence should build `segment_cache`
    and `phrase_cache` once and share them.
    """
    if evidence is None:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.UNKNOWN,
            message="Command evidence was not submitted.",
        )

    if evidence.scope == "session":
        # Matched against call-scoped evidence only: session evidence only grows, so one refused
        # command would fail every later check.
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.NOT_APPLICABLE,
            message="Forbidden commands are checked per call, not over session history.",
        )

    if not evidence.commands:
        # Call-scoped and empty means an edit tool call, which collects no command evidence; PASS
        # would read as a check that ran and found nothing.
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.NOT_APPLICABLE,
            message="No commands were submitted to check.",
        )

    # A cache built for a different gate is tolerated, giving a slower evaluation rather than a 500.
    phrases_by_text = phrase_cache if phrase_cache is not None else {}
    forbidden_phrases = [phrases_by_text.get(phrase) or tokenize_phrase(phrase) for phrase in gate.forbidden]
    segments_by_command = segment_cache if segment_cache is not None else {}

    matched = sorted(
        command
        for command in evidence.commands
        if any(
            _contains_subsequence(segment, phrase)
            for segment in _cached_segments(command, segments_by_command)
            for phrase in forbidden_phrases
        )
    )
    if matched:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.FAIL,
            message=gate.failure_message,
            detail=", ".join(matched),
        )
    return GateResult(
        gate_id=gate.id,
        enforcement=gate.enforcement,
        outcome=Outcome.PASS,
        message="No forbidden commands run.",
    )


def evaluate_command_if_changed(
    gate: CommandIfChangedGate,
    path_evidence: PathEvidence | None,
    command_evidence: CommandEvidence | None,
    *,
    segment_cache: dict[str, list[list[str]]] | None = None,
    phrase_cache: dict[str, list[str]] | None = None,
) -> GateResult:
    """A `call`-scoped command cannot show the required command ran before the edit, so it resolves
    not_applicable and defers to Stop's session evidence.
    """
    if path_evidence is None or command_evidence is None:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.UNKNOWN,
            message="Change or command evidence was not submitted.",
        )

    matched_paths = sorted(path for path in path_evidence.paths if _matches_any(path, gate.when_changed) is not None)
    if not matched_paths:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.NOT_APPLICABLE,
            message="No changed path matched this gate's when_changed globs.",
        )

    if command_evidence.scope == "call":
        # A call's own command cannot show the required command ran and the edit has not happened
        # yet, so the gate defers to Stop's session evidence.
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.NOT_APPLICABLE,
            message="Required-command checks resolve against session history, not one call.",
        )

    if not command_evidence.commands:
        # Session-scoped and empty is a real answer: no commands ran, so the required one did not.
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.FAIL,
            message=gate.failure_message,
            detail=", ".join(matched_paths),
        )

    # A cache built for a different gate is tolerated, giving a slower evaluation rather than a 500.
    phrases_by_text = phrase_cache if phrase_cache is not None else {}
    required_phrases = [phrases_by_text.get(phrase) or tokenize_phrase(phrase) for phrase in gate.require]
    segments_by_command = segment_cache if segment_cache is not None else {}
    satisfied = any(
        _contains_subsequence(segment, phrase)
        for command in command_evidence.commands
        for segment in _cached_segments(command, segments_by_command)
        for phrase in required_phrases
    )
    if satisfied:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.PASS,
            message="A required command ran.",
        )
    return GateResult(
        gate_id=gate.id,
        enforcement=gate.enforcement,
        outcome=Outcome.FAIL,
        message=gate.failure_message,
        detail=", ".join(matched_paths),
    )


def evaluate_path(gate: PathGate, evidence: PathEvidence | None) -> GateResult:
    """The evidence `source` decides whether a submitted path is about to be written, about to be
    read, or reported afterwards by `git status`.
    """
    if evidence is None:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.UNKNOWN,
            message="Path evidence was not submitted.",
        )

    if evidence.source is not None and evidence.source not in gate.runs:
        # Checked before the empty-list branch so a `stop.working_tree`-only gate never reads a
        # PreToolUse call as a clean result.
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.NOT_APPLICABLE,
            message=f"This gate does not run at {evidence.source}.",
        )

    if not evidence.paths:
        # An empty list is submitted for events with no path evidence (Bash PreToolUse), where PASS
        # would read as a check that found nothing.
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.NOT_APPLICABLE,
            message="No paths were submitted to check.",
        )

    matched = sorted(path for path in evidence.paths if _matches_any(path, gate.forbidden) is not None)
    if matched:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.FAIL,
            message=gate.failure_message,
            detail=", ".join(matched),
        )
    return GateResult(
        gate_id=gate.id,
        enforcement=gate.enforcement,
        outcome=Outcome.PASS,
        message="No forbidden paths were submitted.",
    )


def evaluate_judge(gate: JudgeGate, path_evidence: PathEvidence | None, evidence: JudgeEvidence | None) -> GateResult:
    """`evidence` None means this event never runs judge gates (`otari hook` on PreToolUse), so
    not_applicable rather than an advisory warning on every edit.
    """
    if evidence is None:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.NOT_APPLICABLE,
            message="This event does not evaluate judge gates.",
        )

    if gate.when_changed:
        if path_evidence is None:
            return GateResult(
                gate_id=gate.id,
                enforcement=gate.enforcement,
                outcome=Outcome.UNKNOWN,
                message="Path evidence was not submitted.",
            )
        if not matched_changed_paths(gate.when_changed, path_evidence.paths):
            return GateResult(
                gate_id=gate.id,
                enforcement=gate.enforcement,
                outcome=Outcome.NOT_APPLICABLE,
                message="No changed path matched this gate's when_changed globs.",
            )

    verdict = next((v for v in evidence.verdicts if v.gate_id == gate.id), None)
    if verdict is None:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.UNKNOWN,
            message="No model verdict was submitted for this gate.",
        )

    if verdict.outcome == "not_run":
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.NOT_RUN,
            message="This judge gate was skipped.",
            detail=verdict.reasoning or None,
        )

    if verdict.outcome == "error":
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.ERROR,
            message="The model verdict could not be produced.",
            detail=verdict.reasoning or None,
        )

    if verdict.outcome == "fail":
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.FAIL,
            message=gate.failure_message,
            detail=verdict.reasoning or None,
        )

    return GateResult(
        gate_id=gate.id,
        enforcement=gate.enforcement,
        outcome=Outcome.PASS,
        message="The model verdict judged this gate's rubric satisfied.",
        detail=verdict.reasoning or None,
    )


def evaluate_verifier(
    gate: VerifierGate, path_evidence: PathEvidence | None, evidence: CheckEvidence | None
) -> GateResult:
    """A verifier's exit code is reproducible, so unlike a judge gate it may block a required gate;
    `evidence` None resolves not_applicable as for judge.
    """
    if evidence is None:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.NOT_APPLICABLE,
            message="This event does not evaluate verifier gates.",
        )

    if gate.when_changed:
        if path_evidence is None:
            return GateResult(
                gate_id=gate.id,
                enforcement=gate.enforcement,
                outcome=Outcome.UNKNOWN,
                message="Path evidence was not submitted.",
            )
        if not matched_changed_paths(gate.when_changed, path_evidence.paths):
            return GateResult(
                gate_id=gate.id,
                enforcement=gate.enforcement,
                outcome=Outcome.NOT_APPLICABLE,
                message="No changed path matched this gate's when_changed globs.",
            )

    verdict = next((v for v in evidence.verdicts if v.gate_id == gate.id), None)
    if verdict is None:
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.UNKNOWN,
            message="No verifier result was submitted for this gate.",
        )

    if verdict.outcome == "error":
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.ERROR,
            message="The verifier could not be run.",
            detail=verdict.detail or None,
        )

    if verdict.outcome == "fail":
        return GateResult(
            gate_id=gate.id,
            enforcement=gate.enforcement,
            outcome=Outcome.FAIL,
            message=gate.failure_message,
            detail=verdict.detail or None,
        )

    return GateResult(
        gate_id=gate.id,
        enforcement=gate.enforcement,
        outcome=Outcome.PASS,
        message="The verifier reported no violation.",
        detail=verdict.detail or None,
    )
