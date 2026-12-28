from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from otari_agent.domain.evaluators import (
    evaluate_command,
    evaluate_command_if_changed,
    evaluate_judge,
    evaluate_path,
    evaluate_verifier,
    tokenize_commands,
    tokenize_phrases,
)
from otari_agent.domain.policy import PolicyError, parse_policy
from otari_agent.domain.types import (
    PATH_EVIDENCE_SOURCES,
    CheckEvidence,
    CheckVerdict,
    CommandEvidence,
    CommandGate,
    CommandIfChangedGate,
    EvidenceScope,
    GateResult,
    GateSpec,
    JudgeEvidence,
    JudgeGate,
    JudgeVerdict,
    PathEvidence,
    PathGate,
    PolicySpec,
    RunsAt,
    VerifierGate,
)

# Evidence is caller-observed but still bounded input: this caps a pathological request, not a real
# repo.
_MAX_PATH_LENGTH = 4096
_MAX_COMMAND_LENGTH = 4096

# A per-match bound does not bound a whole check, so total match work is estimated as
# pattern_count*total_path_length + path_count*total_pattern_length.
_MAX_MATCH_WORK = 50_000_000

# Many short patterns and paths cost millions of calls despite few bytes, so raw comparison count is
# bounded separately.
_MAX_COMPARISONS = 1_000_000

# Command match cost is a product of pattern tokens and command tokens, so it needs its own bound.
_MAX_COMMAND_WORK = 2_000_000

# Independent of token length: many short phrases against many near-empty commands is still one
# comparison per pair.
_MAX_COMMAND_COMPARISONS = 500_000

# shlex.split costs time per character, so this caps raw characters before any command is tokenized.
_MAX_TOTAL_COMMAND_CHARS = 2_000_000


class PolicyCheckError(Exception): ...


@dataclass(frozen=True, slots=True)
class PolicyCheckResult:
    policy_id: str
    schema_version: str
    results: tuple[GateResult, ...]
    blocked: bool


def _evaluate_gate(
    gate: GateSpec,
    path_evidence: PathEvidence | None,
    command_evidence: CommandEvidence | None,
    judge_evidence: JudgeEvidence | None,
    check_evidence: CheckEvidence | None,
    segment_cache: dict[str, list[list[str]]] | None,
    phrase_cache: dict[str, list[str]] | None,
) -> GateResult:
    if isinstance(gate, PathGate):
        return evaluate_path(gate, path_evidence)
    if isinstance(gate, CommandGate):
        return evaluate_command(gate, command_evidence, segment_cache=segment_cache, phrase_cache=phrase_cache)
    if isinstance(gate, JudgeGate):
        return evaluate_judge(gate, path_evidence, judge_evidence)
    if isinstance(gate, VerifierGate):
        return evaluate_verifier(gate, path_evidence, check_evidence)
    return evaluate_command_if_changed(
        gate, path_evidence, command_evidence, segment_cache=segment_cache, phrase_cache=phrase_cache
    )


def run_policy_check(
    policy_yaml: str,
    *,
    source: str,
    paths: Sequence[str] | None,
    commands: Sequence[str] | None,
    path_source: RunsAt | None = None,
    command_scope: EvidenceScope = "call",
    judge_results: Sequence[JudgeVerdict] | None = None,
    check_results: Sequence[CheckVerdict] | None = None,
) -> PolicyCheckResult:
    """`None` means that evidence kind is never collected (unknown or not_applicable); an empty
    sequence means none was found (not_applicable).
    """
    try:
        spec = parse_policy(policy_yaml, source=source)
    except PolicyError as exc:
        raise PolicyCheckError(str(exc)) from exc
    return check_policy(
        spec,
        paths=paths,
        commands=commands,
        path_source=path_source,
        command_scope=command_scope,
        judge_results=judge_results,
        check_results=check_results,
    )


def check_policy(
    spec: PolicySpec,
    *,
    paths: Sequence[str] | None,
    commands: Sequence[str] | None,
    path_source: RunsAt | None = None,
    command_scope: EvidenceScope = "call",
    judge_results: Sequence[JudgeVerdict] | None = None,
    check_results: Sequence[CheckVerdict] | None = None,
    max_command_length: int | None = _MAX_COMMAND_LENGTH,
) -> PolicyCheckResult:
    for path in paths or ():
        if len(path) > _MAX_PATH_LENGTH:
            raise PolicyCheckError(f"paths entry exceeds {_MAX_PATH_LENGTH} characters.")
    if max_command_length is not None:
        for command in commands or ():
            if len(command) > max_command_length:
                raise PolicyCheckError(f"commands entry exceeds {max_command_length} characters.")

    path_gates = [gate for gate in spec.gates if isinstance(gate, PathGate)]
    command_gates = [gate for gate in spec.gates if isinstance(gate, CommandGate)]
    command_if_changed_gates = [gate for gate in spec.gates if isinstance(gate, CommandIfChangedGate)]
    judge_gates = [gate for gate in spec.gates if isinstance(gate, JudgeGate)]
    verifier_gates = [gate for gate in spec.gates if isinstance(gate, VerifierGate)]

    # A submitted path list must name the moment it was read at, or `runs` means nothing; refused
    # rather than defaulted, as any default disables some gate.
    if paths and path_source not in PATH_EVIDENCE_SOURCES:
        # A path read at `stop.session` or `pre_tool_use.command` is not a moment a path gate can
        # declare, so accepting it would silently disable every gate.
        raise PolicyCheckError(
            f"paths was submitted with path_source={path_source!r}, which no "
            "path gate can be declared to run at, so none of them could resolve against it. Submit one "
            f"of: {', '.join(PATH_EVIDENCE_SOURCES)}."
        )
    path_evidence = PathEvidence(paths=tuple(dict.fromkeys(paths)), source=path_source) if paths is not None else None
    path_list = path_evidence.paths if path_evidence is not None else ()
    path_globs = (
        [glob for gate in path_gates for glob in gate.forbidden]
        + [glob for gate in command_if_changed_gates for glob in gate.when_changed]
        + [glob for gate in judge_gates for glob in gate.when_changed]
        + [glob for gate in verifier_gates for glob in gate.when_changed]
    )
    pattern_count = len(path_globs)
    total_pattern_length = sum(len(glob) for glob in path_globs)
    path_count = len(path_list)
    total_path_length = sum(len(path) for path in path_list)
    estimated_work = pattern_count * total_path_length + path_count * total_pattern_length
    comparisons = pattern_count * path_count
    if estimated_work > _MAX_MATCH_WORK or comparisons > _MAX_COMPARISONS:
        raise PolicyCheckError(
            f"This policy and evidence would take an estimated {estimated_work:,} match operations "
            f"across {comparisons:,} pattern/path comparisons, over this build's limits "
            f"({_MAX_MATCH_WORK:,} and {_MAX_COMPARISONS:,} respectively). Narrow the policy's "
            "forbidden globs or the submitted paths."
        )

    command_evidence = (
        CommandEvidence(commands=tuple(dict.fromkeys(commands)), scope=command_scope) if commands is not None else None
    )
    # Gated on command evidence being present: tokenizing is the cost `_MAX_TOTAL_COMMAND_CHARS`
    # bounds, and nothing to check must not pay it.
    segment_cache: dict[str, list[list[str]]] | None = None
    phrase_cache: dict[str, list[str]] | None = None
    if (command_gates or command_if_changed_gates) and command_evidence is not None:
        total_command_chars = sum(len(command) for command in command_evidence.commands)
        if total_command_chars > _MAX_TOTAL_COMMAND_CHARS:
            raise PolicyCheckError(
                f"Submitted commands total {total_command_chars:,} characters, over the "
                f"{_MAX_TOTAL_COMMAND_CHARS:,} limit. Narrow the submitted commands."
            )

        # Tokenized once and shared by the estimate and every command gate's evaluation, which would
        # otherwise re-tokenize per gate.
        segment_cache = tokenize_commands(command_evidence.commands)

        command_phrases = tuple(phrase for gate in command_gates for phrase in gate.forbidden) + tuple(
            phrase for gate in command_if_changed_gates for phrase in gate.require
        )
        phrase_cache = tokenize_phrases(command_phrases)
        # Counted per gate occurrence, not per distinct phrase: the phrase cache tokenizes once but
        # each gate still runs its own match.
        phrase_count = sum(len(gate.forbidden) for gate in command_gates) + sum(
            len(gate.require) for gate in command_if_changed_gates
        )
        total_phrase_tokens = sum(
            len(phrase_cache[phrase]) for gate in command_gates for phrase in gate.forbidden
        ) + sum(len(phrase_cache[phrase]) for gate in command_if_changed_gates for phrase in gate.require)
        command_count = len(command_evidence.commands)
        total_command_tokens = sum(len(segment) for segments in segment_cache.values() for segment in segments)
        estimated_command_work = total_phrase_tokens * total_command_tokens
        command_comparisons = phrase_count * command_count
        if estimated_command_work > _MAX_COMMAND_WORK or command_comparisons > _MAX_COMMAND_COMPARISONS:
            raise PolicyCheckError(
                f"This policy and evidence would take an estimated {estimated_command_work:,} command match "
                f"operations across {command_comparisons:,} phrase/command comparisons, over this build's "
                f"limits ({_MAX_COMMAND_WORK:,} and {_MAX_COMMAND_COMPARISONS:,} respectively). Narrow "
                "the policy's forbidden phrases or the submitted commands."
            )

    judge_evidence = JudgeEvidence(verdicts=tuple(judge_results)) if judge_results is not None else None
    check_evidence = CheckEvidence(verdicts=tuple(check_results)) if check_results is not None else None

    # Evaluated in declaration order so a caller reading `results` positionally sees the policy's
    # order.
    results = tuple(
        _evaluate_gate(
            gate, path_evidence, command_evidence, judge_evidence, check_evidence, segment_cache, phrase_cache
        )
        for gate in spec.gates
    )
    if spec.gate_sources:
        results = tuple(replace(result, source=spec.gate_sources.get(result.gate_id)) for result in results)
    blocked = any(result.enforcement == "required" and result.outcome.is_blocking for result in results)

    return PolicyCheckResult(
        policy_id=spec.policy_id,
        schema_version=spec.schema_version,
        results=results,
        blocked=blocked,
    )
