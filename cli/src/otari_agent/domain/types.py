from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Literal, TypeVar, get_args

Enforcement = Literal["required", "advisory"]

EvidenceScope = Literal["call", "session"]

# No value covers a path a shell touches before it runs; `stop.working_tree` catches writes
# afterwards, and nothing can catch reads.
RunsAt = Literal[
    # Blind to a shell write, which `stop.working_tree` catches afterwards.
    "pre_tool_use.edit_target",
    # Blind to a shell read (`cat`, `less`), and no after-the-fact source catches it: a read leaves
    # nothing for `git status`.
    "pre_tool_use.read_target",
    # Cannot see inside a script the command invokes.
    "pre_tool_use.command",
    "stop.working_tree",
    "stop.session",
    "stop.verifier",
]

# Narrower than RunsAt so a request labeling a path list `stop.session` is refused, not silently
# resolving every path gate not_applicable.
PathEvidenceSource = Literal["pre_tool_use.edit_target", "pre_tool_use.read_target", "stop.working_tree"]
PATH_EVIDENCE_SOURCES: tuple[PathEvidenceSource, ...] = get_args(PathEvidenceSource)

GateType = Literal["command", "command_if_changed", "judge", "path", "verifier"]
GATE_TYPES: tuple[GateType, ...] = get_args(GateType)

# Unknown and error are on the blocking side so a check that could not run is never mistaken for one
# that passed.
_NON_BLOCKING = frozenset({"pass", "not_applicable"})


class Outcome(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"
    ERROR = "error"
    NOT_APPLICABLE = "not_applicable"
    NOT_RUN = "not_run"

    @property
    def is_blocking(self) -> bool:
        """Independent of enforcement: an advisory gate with a blocking outcome still only warns."""
        return self.value not in _NON_BLOCKING


class WarningCode(str, Enum):
    gate_types: frozenset[GateType]

    def __new__(cls, value: str, *gate_types: GateType) -> WarningCode:
        member = str.__new__(cls, value)
        member._value_ = value
        member.gate_types = frozenset(gate_types)
        return member

    BACKSLASH_IN_GLOB = "backslash-in-glob", "command_if_changed", "judge", "path", "verifier"
    GLOB_MATCHES_NO_FILE = "glob-matches-no-file", "command_if_changed", "judge", "verifier"
    GLOB_MISSES_SHALLOWER_DEPTH = "glob-misses-shallower-depth", "command_if_changed", "judge", "path", "verifier"
    JUDGE_GATE_CAP = "judge-gate-cap", "judge"
    SHELL_READ_UNSEEN = "shell-read-unseen", "path"
    SHELL_WRITE_UNSEEN = "shell-write-unseen", "path"
    SINGLE_TOKEN_PHRASE = "single-token-phrase", "command"
    VERIFIER_GATE_CAP = "verifier-gate-cap", "verifier"


@dataclass(frozen=True, slots=True)
class PathGate:
    """A shell write is invisible to `pre_tool_use.edit_target` but caught by `stop.working_tree`; a
    shell read is caught by nothing and needs a CommandGate.
    """

    id: str
    enforcement: Enforcement
    runs: tuple[RunsAt, ...]
    forbidden: tuple[str, ...]
    message: str = ""
    accept_warnings: tuple[WarningCode, ...] = field(default=(), kw_only=True)
    type: Literal["path"] = "path"

    @property
    def failure_message(self) -> str:
        return self.message or "A path this gate forbids was matched."


@dataclass(frozen=True, slots=True)
class CommandGate:
    """Matching is token-based within one separator-delimited segment, so `npm` does not match
    `pnpm`; it sees only literal command text.
    """

    id: str
    enforcement: Enforcement
    runs: tuple[RunsAt, ...]
    forbidden: tuple[str, ...]
    message: str = ""
    accept_warnings: tuple[WarningCode, ...] = field(default=(), kw_only=True)
    type: Literal["command"] = "command"

    @property
    def failure_message(self) -> str:
        return self.message or "A command this gate forbids was run."


@dataclass(frozen=True, slots=True)
class CommandIfChangedGate:
    """`require` is an OR: any one phrase satisfies the gate; meaningful mainly on Stop, where
    session command evidence exists.
    """

    id: str
    enforcement: Enforcement
    runs: tuple[RunsAt, ...]
    when_changed: tuple[str, ...]
    require: tuple[str, ...]
    message: str = ""
    accept_warnings: tuple[WarningCode, ...] = field(default=(), kw_only=True)
    type: Literal["command_if_changed"] = "command_if_changed"

    @property
    def failure_message(self) -> str:
        return self.message or "A watched path changed without this gate's required command."


@dataclass(frozen=True, slots=True)
class JudgeGate:
    """`enforcement` is always advisory because a model's verdict is not reproducible and its diff
    and transcript input can be prompt-injected.
    """

    id: str
    enforcement: Literal["advisory"]
    runs: tuple[RunsAt, ...]
    rubric: str
    message: str = ""
    when_changed: tuple[str, ...] = ()
    judge_cli: tuple[str, ...] | None = None
    priority: int = 0
    accept_warnings: tuple[WarningCode, ...] = field(default=(), kw_only=True)
    type: Literal["judge"] = "judge"

    @property
    def failure_message(self) -> str:
        """The rubric is not the fallback: it is an instruction to the judging model and reads as a
        non sequitur to the person who tripped it.
        """
        return self.message or "This turn did not meet this gate's rubric."


@dataclass(frozen=True, slots=True)
class VerifierGate:
    """A verifier's exit code is 0 pass, 1 fail, else error; the caller resolves the script against
    the repo root and refuses a path that climbs out.
    """

    id: str
    enforcement: Enforcement
    runs: tuple[RunsAt, ...]
    verifier: str
    message: str = ""
    when_changed: tuple[str, ...] = ()
    priority: int = 0
    accept_warnings: tuple[WarningCode, ...] = field(default=(), kw_only=True)
    type: Literal["verifier"] = "verifier"

    @property
    def failure_message(self) -> str:
        return self.message or "This gate's verifier reported a failure."


GateSpec = PathGate | CommandGate | CommandIfChangedGate | JudgeGate | VerifierGate

# Only judge and verifier gates are capped per run, so only their `priority` means anything; other
# gate types always run.
CappedGate = TypeVar("CappedGate", JudgeGate, VerifierGate)


def by_priority(gates: Sequence[CappedGate]) -> list[CappedGate]:
    """Stable, so gates sharing a priority keep declaration order."""
    return sorted(gates, key=lambda gate: -gate.priority)


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """`gate_sources` is populated only for a composed policy; a single-file policy leaves it empty."""

    schema_version: str
    policy_id: str
    gates: tuple[GateSpec, ...]
    gate_sources: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class PathEvidence:
    """`source` says which moment the paths come from; a gate not listing it resolves
    not_applicable, so Bash PreToolUse's empty list is not a clean tree.
    """

    paths: tuple[str, ...]
    source: RunsAt | None = None


@dataclass(frozen=True, slots=True)
class CommandEvidence:
    """`scope` "call" is one tool call, useless for "did that command ever run"; "session" is every
    command so far, from a Stop hook's transcript.
    """

    commands: tuple[str, ...]
    scope: EvidenceScope = "call"


@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    """`outcome` "error" means the caller's model call failed or was unparseable; "fail" means the
    model judged the rubric unmet.
    """

    gate_id: str
    outcome: Literal["pass", "fail", "error", "not_run"]
    reasoning: str


@dataclass(frozen=True, slots=True)
class JudgeEvidence:
    """A verdict is keyed to its gate, so a missing id resolves unknown; `evidence` None to
    `evaluate_judge` means the event never runs judge gates.
    """

    verdicts: tuple[JudgeVerdict, ...]


@dataclass(frozen=True, slots=True)
class CheckVerdict:
    """`outcome` "error" means the script could not run or exited other than 0 or 1; "fail" is exit
    1.
    """

    gate_id: str
    outcome: Literal["pass", "fail", "error"]
    detail: str


@dataclass(frozen=True, slots=True)
class CheckEvidence:
    """A verdict names its gate, so a missing id resolves unknown; `evidence` None means the event
    never runs verifier gates, resolving not_applicable.
    """

    verdicts: tuple[CheckVerdict, ...]


@dataclass(frozen=True, slots=True)
class GateResult:
    """`source` is set only for a policy composed from more than one file."""

    gate_id: str
    enforcement: Enforcement
    outcome: Outcome
    message: str
    detail: str | None = None
    source: str | None = None
