"""A finding here is a policy that runs but does not mean what its author intended, worse than a
parse error because a never-matching gate looks clean.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from otari_agent.domain.evaluators import (
    COMMAND_SEPARATORS,
    any_path_matches,
    matched_changed_paths,
    tokenize_phrase,
    tokenize_phrase_with_separators,
)
from otari_agent.domain.types import (
    CappedGate,
    CommandGate,
    CommandIfChangedGate,
    GateSpec,
    JudgeGate,
    PathGate,
    PolicySpec,
    VerifierGate,
    WarningCode,
    by_priority,
)

# A warning never blocks on its own because each has a legitimate exception; an error is a gate that
# provably cannot do its job.
Severity = Literal["error", "warning"]


@dataclass(frozen=True, slots=True)
class Finding:
    severity: Severity
    gate_id: str | None
    message: str
    code: WarningCode | None = None
    accepted: bool = False

    def __post_init__(self) -> None:
        if self.severity == "warning" and self.code is None:
            raise ValueError("A warning finding needs a code.")
        if self.severity == "error" and self.code is not None:
            raise ValueError(f"An error finding cannot have the code {self.code.value!r}.")
        if self.accepted and self.severity == "error":
            raise ValueError("An error finding cannot be accepted.")


def _gate_warning(gate: GateSpec, code: WarningCode, message: str) -> Finding:
    return Finding("warning", gate.id, message, code=code, accepted=code in gate.accept_warnings)


def _glob_fields(gate: GateSpec) -> Iterator[tuple[str, tuple[str, ...]]]:
    if isinstance(gate, PathGate):
        yield "forbidden", gate.forbidden
    elif isinstance(gate, CommandIfChangedGate | JudgeGate | VerifierGate):
        yield "when_changed", gate.when_changed


def _phrase_fields(gate: GateSpec) -> Iterator[tuple[str, tuple[str, ...]]]:
    if isinstance(gate, CommandGate):
        yield "forbidden", gate.forbidden
    elif isinstance(gate, CommandIfChangedGate):
        yield "require", gate.require


def shallower_twin(glob: str) -> str | None:
    """`**` consumes at least one segment, so `**/CLAUDE.md` never reaches the root file; the twin
    is the glob with the `**` segment removed.
    """
    segments = glob.split("/")
    if "**" not in segments:
        return None
    index = segments.index("**")
    if index == len(segments) - 1:
        return None
    return "/".join(segments[:index] + segments[index + 1 :])


# A repo-relative path from Git never has an empty, `.` or `..` segment, so a glob with one
# (including leading `/` or `./`) can never match.
_UNREACHABLE_SEGMENTS = frozenset({"", ".", ".."})


def unreachable_glob(glob: str) -> str | None:
    for segment in glob.split("/"):
        if segment in _UNREACHABLE_SEGMENTS:
            spelled = "an empty" if segment == "" else f"a {segment!r}"
            return (
                f"glob {glob!r} has {spelled} path segment, and a repo-relative path never "
                "does, so this pattern can never match. Spell it relative to the repo root "
                "with no leading '/' or './'."
            )
    return None


# A `require` list is an OR, so `["make a", "make b"]` passes after `make a`; one gate per required
# command is the fix, unlike `forbidden`.
_SPLIT_ADVICE = {
    "forbidden": "Split it into one phrase per command; any one of them matching refuses the call.",
    "require": (
        "Give each required command a gate of its own. Do not split it across `require` entries: "
        "any one entry satisfies a gate, so the split list would pass as soon as the first command ran."
    ),
}


def unmatchable_phrase(phrase: str, *, field: str) -> str | None:
    """A phrase carrying a separator spans a segment boundary so never matches; on `require` the
    gate can never be satisfied and blocks every matching turn.
    """
    # Command-style tokenization, since a separator typed without spaces (`npm install;`) stays
    # glued to its word otherwise and the phrase reads as clean.
    tokens = tokenize_phrase_with_separators(phrase)
    offenders = sorted({token for token in tokens if token in COMMAND_SEPARATORS})
    if not offenders:
        return None
    return (
        f"phrase {phrase!r} contains the shell separator(s) {', '.join(repr(o) for o in offenders)}, "
        "and a phrase is matched within one separator-delimited segment of a command, so this can "
        f"never match any command at all. {_SPLIT_ADVICE[field]}"
    )


def _mentioned_by_a_command_gate(globs: tuple[str, ...], spec: PolicySpec) -> bool:
    """Not a coverage proof: it cannot tell whether the command gate catches every spelling of the
    read, only whether the author addressed the shell.
    """
    for other in spec.gates:
        if not isinstance(other, CommandGate):
            continue
        for phrase in other.forbidden:
            try:
                tokens = tokenize_phrase(phrase)
            except ValueError:  # pragma: no cover - parse already proved it tokenizes
                continue
            if matched_changed_paths(globs, tuple(tokens)):
                return True
    return False


def _path_gate_blind_spots(gate: PathGate, spec: PolicySpec) -> Iterator[Finding]:
    """A shell read leaves nothing for `git status`, so its warning points at a `command` gate; both
    warnings must clear or `--strict` fails forever.
    """
    sources = frozenset(gate.runs)
    if "pre_tool_use.edit_target" in sources and "stop.working_tree" not in sources:
        yield _gate_warning(
            gate,
            WarningCode.SHELL_WRITE_UNSEEN,
            "runs at pre_tool_use.edit_target with no stop.working_tree beside it, so it sees the "
            "path an edit tool declares and nothing a shell command writes (a redirect, `sed -i`, a "
            "heredoc, `cp`, a script). Add stop.working_tree for a backstop over the finished tree.",
        )
    if "pre_tool_use.read_target" in sources and not _mentioned_by_a_command_gate(gate.forbidden, spec):
        yield _gate_warning(
            gate,
            WarningCode.SHELL_READ_UNSEEN,
            "runs at pre_tool_use.read_target, which sees the Read tool and nothing a shell command "
            "reads (`cat`, `less`, `head`). Unlike a write, nothing catches that afterwards: a read "
            "changes nothing, so no stop source can see one, and no command gate here names any of "
            "these paths. Add one if a shell read of them matters too.",
        )


def _cap_warning(label: str, code: WarningCode, limit: int, gates: Sequence[CappedGate]) -> Finding | None:
    if len(gates) <= limit:
        return None
    skipped = gates[limit:]
    message = (
        f"{len(gates)} {label} gates, over the {limit} one Stop event evaluates. On a "
        f"session where every one applies, these are skipped: {', '.join(gate.id for gate in skipped)}. "
        "Scope them with when_changed so fewer apply at once, or raise the priority of "
        "the ones that must run."
    )
    unaccepted = [gate.id for gate in skipped if code not in gate.accept_warnings]
    if unaccepted and len(unaccepted) < len(skipped):
        verb = "does" if len(unaccepted) == 1 else "do"
        message += f" Of those, {', '.join(unaccepted)} {verb} not accept {code.value}."
    return Finding("warning", None, message, code=code, accepted=not unaccepted)


def _glob_reaches_a_file(glob: str, globs: tuple[str, ...], tree: tuple[str, ...]) -> bool:
    """A `**` glob and its shallower twin are written as a pair, so a file either one reaches covers
    both.
    """
    pair = tuple(
        other for other in globs if other == glob or shallower_twin(other) == glob or shallower_twin(glob) == other
    )
    return any_path_matches(pair, tree)


def validate_policy(
    spec: PolicySpec,
    *,
    judge_gate_limit: int,
    verifier_gate_limit: int,
    probe_verifier: Callable[[VerifierGate], str | None] | None = None,
    repo_files: Sequence[str] | None = None,
    tree_gate_ids: Collection[str] | None = None,
) -> tuple[Finding, ...]:
    """`repo_files` checks only `when_changed` globs, since a `forbidden` glob matching nothing is
    the gate working.
    """
    findings: list[Finding] = []
    tree = tuple(repo_files) if repo_files is not None else None

    for gate in spec.gates:
        check_tree = tree is not None and (tree_gate_ids is None or gate.id in tree_gate_ids)
        for field, globs in _glob_fields(gate):
            for glob in globs:
                dead = unreachable_glob(glob)
                if dead is not None:
                    findings.append(Finding("error", gate.id, f"{field} {dead}"))
                    continue
                if "\\" in glob:
                    findings.append(
                        _gate_warning(
                            gate,
                            WarningCode.BACKSLASH_IN_GLOB,
                            f"{field} glob {glob!r} contains a backslash, and a glob is matched "
                            "against repo-relative POSIX paths split on '/'. If that was meant as "
                            "a path separator, spell it with '/'.",
                        )
                    )
                if (
                    check_tree
                    and tree is not None
                    and field == "when_changed"
                    and "\\" not in glob
                    and not _glob_reaches_a_file(glob, globs, tree)
                ):
                    findings.append(
                        _gate_warning(
                            gate,
                            WarningCode.GLOB_MATCHES_NO_FILE,
                            f"{field} glob {glob!r} matches no file in the repo. "
                            "If it names a file that does not exist yet, such as build output, "
                            "accept this warning on the gate.",
                        )
                    )
                twin = shallower_twin(glob)
                # Coverage, not string identity: `["*.md", "**/CLAUDE.md"]` already reaches the root
                # file through `*.md`.
                if twin is not None and not matched_changed_paths(globs, (twin,)):
                    findings.append(
                        _gate_warning(
                            gate,
                            WarningCode.GLOB_MISSES_SHALLOWER_DEPTH,
                            f"{field} glob {glob!r} can never match {twin!r}, and no other {field} "
                            "glob covers it either: '**' must consume at least one path segment. "
                            f"Add {twin!r} beside it to cover that depth too.",
                        )
                    )

        for field, phrases in _phrase_fields(gate):
            findings.extend(
                Finding("error", gate.id, f"{field} {problem}")
                for phrase in phrases
                if (problem := unmatchable_phrase(phrase, field=field)) is not None
            )

        if isinstance(gate, CommandGate):
            # Single-token is checked on `forbidden` only: over-matching there refuses real work,
            # while a bare `require` path covers every spelling a session uses.
            findings.extend(
                _gate_warning(
                    gate,
                    WarningCode.SINGLE_TOKEN_PHRASE,
                    f"forbidden phrase {phrase!r} is a single token, so it matches that word "
                    "anywhere in a command, including one that only mentions it "
                    f"(`grep -rn {phrase} .`). Prefer a phrase naming a real invocation.",
                )
                for phrase in gate.forbidden
                # A phrase that can never match cannot over-match either, so the two findings are
                # not both reported.
                if unmatchable_phrase(phrase, field="forbidden") is None and len(tokenize_phrase(phrase)) == 1
            )

        if isinstance(gate, PathGate):
            findings.extend(_path_gate_blind_spots(gate, spec))

        if isinstance(gate, VerifierGate) and probe_verifier is not None:
            problem = probe_verifier(gate)
            if problem is not None:
                findings.append(Finding("error", gate.id, problem))

    # Caps apply after `when_changed` filtering, so this counts the worst case, in `by_priority`
    # order so reported skips are the ones really skipped.
    judges = by_priority([gate for gate in spec.gates if isinstance(gate, JudgeGate)])
    verifiers = by_priority([gate for gate in spec.gates if isinstance(gate, VerifierGate)])
    caps = (
        _cap_warning("judge", WarningCode.JUDGE_GATE_CAP, judge_gate_limit, judges),
        _cap_warning("verifier", WarningCode.VERIFIER_GATE_CAP, verifier_gate_limit, verifiers),
    )
    findings.extend(cap for cap in caps if cap is not None)

    return tuple(findings)
