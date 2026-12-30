from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, cast

import yaml

from otari_agent.domain.evaluators import tokenize_phrase
from otari_agent.domain.types import (
    GATE_TYPES,
    PATH_EVIDENCE_SOURCES,
    CommandGate,
    CommandIfChangedGate,
    Enforcement,
    GateSpec,
    JudgeGate,
    PathGate,
    PolicySpec,
    RunsAt,
    VerifierGate,
    WarningCode,
)

# Exported so a caller enforcing its own request limit, such as the Hook Server route, shares this
# number.
MAX_POLICY_BYTES = 256 * 1024

# Per file, not per composed set, so a file that parses alone stays legal when composed; file count
# is bounded instead.
MAX_POLICY_FILES = 64

# Matches JudgeVerdictRequest.gate_id's cap: a longer id could never receive a verdict, and the 422
# would fail open every gate in the policy.
MAX_GATE_ID_LENGTH = 200

# Python refuses to print an integer past 4,300 digits, and no field of a policy needs one near that.
_MAX_NUMBER_LENGTH = 64

_SUPPORTED_SCHEMA_VERSIONS = {"1.0"}

# Only a path is knowable at more than one moment, so four gate types admit one value; `runs` is
# required anyway so a wrong value is a parse error.
_LEGAL_RUNS_BY_GATE_TYPE = {
    "path": PATH_EVIDENCE_SOURCES,
    "command": ("pre_tool_use.command",),
    "command_if_changed": ("stop.session",),
    "judge": ("stop.session",),
    "verifier": ("stop.verifier",),
}
_SUPPORTED_GATE_TYPES = frozenset(GATE_TYPES)
_SUPPORTED_ENFORCEMENTS = {"required", "advisory"}

# A model's verdict is not reproducible, so a judge gate may never block a required gate; checked at
# policy load, not left to the caller.
_JUDGE_ENFORCEMENTS = {"advisory"}

_SUPPORTED_JUDGE_CLIS = {"claude", "codex", "pi"}

# `**` recurses over every split point in `_segments_match`, so one per glob keeps matching non-
# backtracking.
_MAX_DOUBLE_STAR_PER_GLOB = 1

_TOP_LEVEL_FIELDS = {"schema_version", "policy", "gates"}
_POLICY_FIELDS = {"id", "description"}
_COMMON_GATE_FIELDS = {"accept_warnings", "enforcement", "id", "message", "runs", "type"}
_GATE_FIELDS_BY_TYPE = {
    "path": _COMMON_GATE_FIELDS | {"forbidden"},
    "command": _COMMON_GATE_FIELDS | {"forbidden"},
    "command_if_changed": _COMMON_GATE_FIELDS | {"when_changed", "require"},
    "judge": _COMMON_GATE_FIELDS | {"rubric", "when_changed", "judge_cli", "priority"},
    "verifier": _COMMON_GATE_FIELDS | {"verifier", "when_changed", "priority"},
}

_MAX_RUBRIC_BYTES = 16 * 1024

_MAX_VERIFIER_LENGTH = 4096

# A real policy nests a handful of levels deep, and building the document recurses once per level.
_MAX_POLICY_NESTING = 50

# Aliases are bounded by what they add together, not by how many there are, and they may add as much
# as a whole document holds: ten gates may share one short list.
_MAX_ALIASED_WEIGHT = MAX_POLICY_BYTES


class PolicyError(Exception):
    """A policy the parser could not fully understand must never silently evaluate as no gates."""


class _DuplicateKeyLoader(yaml.SafeLoader): ...


def _construct_mapping(loader: Any, node: yaml.MappingNode) -> dict[Any, Any]:
    """`loader` is untyped because PyYAML's C loader is not a subclass of its pure-Python one."""
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            # YAML permits a sequence or mapping as a key, which Python cannot hash; raising here
            # keeps it a PolicyError rather than a 500.
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found unhashable key",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


def _construct_int(loader: Any, node: Any) -> int:
    # Read through construct_scalar, which also takes the text from a `=` mapping.
    if len(loader.construct_scalar(node)) > _MAX_NUMBER_LENGTH:
        raise yaml.constructor.ConstructorError(
            None, None, f"found a number longer than {_MAX_NUMBER_LENGTH} characters", node.start_mark
        )
    return cast(int, loader.construct_yaml_int(node))


_INT_TAG = "tag:yaml.org,2002:int"

_DuplicateKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
_DuplicateKeyLoader.add_constructor(_INT_TAG, _construct_int)


# `CSafeLoader` is absent where PyYAML is built without libyaml.
if hasattr(yaml, "CSafeLoader"):

    class _FastDuplicateKeyLoader(yaml.CSafeLoader): ...

    _FastDuplicateKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
    _FastDuplicateKeyLoader.add_constructor(_INT_TAG, _construct_int)
    _fast_loader: Any = _FastDuplicateKeyLoader
else:
    _fast_loader = _DuplicateKeyLoader


def _with_snippets(error: yaml.YAMLError, raw_yaml: str) -> yaml.YAMLError:
    """libyaml's marks carry a position and no text, so its errors would show no line."""
    # The NUL ends the last line, which get_snippet would otherwise walk off the end of the text.
    buffered = raw_yaml + "\0"
    if isinstance(error, yaml.MarkedYAMLError):
        error.context_mark = _marked(error.context_mark, buffered)
        error.problem_mark = _marked(error.problem_mark, buffered)
    return error


def _marked(mark: Any, buffered_yaml: str) -> Any:
    if mark is None or mark.buffer is not None:
        return mark
    return yaml.Mark(mark.name, mark.index, mark.line, mark.column, buffered_yaml, mark.index)


def _refuse_what_the_document_weighs(raw_yaml: str, source: str) -> None:
    """Reads the events only, which does not recurse."""
    # A stack of [weight, anchor or None] for every open collection: an anchor weighs what its
    # collection holds when the collection ends, and an alias weighs what its anchor weighs.
    open_collections: list[list[Any]] = []
    anchor_weights: dict[str, int] = {}
    aliased_weight = 0
    try:
        for event in yaml.parse(raw_yaml, Loader=_fast_loader):
            if isinstance(event, (yaml.SequenceStartEvent, yaml.MappingStartEvent)):
                open_collections.append([1, getattr(event, "anchor", None)])
                if len(open_collections) > _MAX_POLICY_NESTING:
                    raise PolicyError(f"{source} is nested more than {_MAX_POLICY_NESTING} levels deep.")
            elif isinstance(event, (yaml.SequenceEndEvent, yaml.MappingEndEvent)):
                weight, anchor = open_collections.pop()
                if anchor is not None:
                    anchor_weights[anchor] = weight
                if open_collections:
                    open_collections[-1][0] += weight
            elif isinstance(event, yaml.AliasEvent):
                weight = anchor_weights.get(event.anchor, 1)
                aliased_weight += weight
                if aliased_weight > _MAX_ALIASED_WEIGHT:
                    raise PolicyError(f"{source} repeats YAML aliases past {_MAX_ALIASED_WEIGHT} characters of value.")
                if open_collections:
                    open_collections[-1][0] += weight
            elif isinstance(event, yaml.ScalarEvent):
                weight = 1 + len(event.value or "")
                if event.anchor is not None:
                    anchor_weights[event.anchor] = weight
                if open_collections:
                    open_collections[-1][0] += weight
    except PolicyError:
        raise
    except Exception:
        # Not this pass's to report: the loader that would read the document reports it. The pure
        # one also raises a plain ValueError.
        return


def _load_policy_document(raw_yaml: str, source: str) -> Any:
    _refuse_what_the_document_weighs(raw_yaml, source)
    try:
        # codeql[py/unsafe-deserialization]
        return yaml.load(raw_yaml, Loader=_fast_loader)
    except yaml.YAMLError as exc:
        raise PolicyError(f"{source} is not valid YAML: {_with_snippets(exc, raw_yaml)}") from exc
    except Exception as exc:
        # Some tags raise a plain ValueError, KeyError or worse from the constructor rather than a
        # YAMLError, and every caller of this handles only PolicyError.
        raise PolicyError(f"{source} is not valid YAML: {exc}") from exc


def _require_fields(document: dict[str, Any], known: set[str], where: str) -> None:
    unknown = set(document) - known
    if unknown:
        # A YAML mapping key need not be a string (`42: foo`), so sorting or joining `unknown`
        # directly could raise TypeError on mixed types.
        formatted = sorted(repr(key) for key in unknown)
        raise PolicyError(f"Unknown field(s) in {where}: {', '.join(formatted)}.")


def _require_string_list(raw: dict[str, Any], field: str, gate_id: str, gate_type: str) -> list[str]:
    """Duplicates are collapsed at parse time so repeating an entry cannot multiply the Hook
    Server's per-request match work.
    """
    value = raw.get(field)
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
        raise PolicyError(f"Gate {gate_id!r} (type {gate_type!r}) needs a non-empty list of {field!r} entries.")
    return list(dict.fromkeys(value))


def _double_star_segment_count(pattern: str) -> int:
    """`a****b` is a literal-with-stars segment the linear matcher handles safely, so it is not
    counted.
    """
    return sum(1 for segment in pattern.split("/") if segment == "**")


def _parse_glob_list(gate_id: str, field: str, globs: list[str]) -> list[str]:
    for glob in globs:
        # Only a segment that is exactly `**` crosses directories and recurses in `_segments_match`.
        if _double_star_segment_count(glob) > _MAX_DOUBLE_STAR_PER_GLOB:
            raise PolicyError(
                f"Gate {gate_id!r}: {field} glob {glob!r} uses '**' as its own path "
                f"segment more than {_MAX_DOUBLE_STAR_PER_GLOB} time(s)."
            )
    return globs


def _parse_phrase_list(gate_id: str, field: str, phrases: list[str]) -> list[str]:
    for phrase in phrases:
        try:
            phrase_tokens = tokenize_phrase(phrase)
        except ValueError as exc:
            raise PolicyError(
                f"Gate {gate_id!r}: {field} phrase {phrase!r} is not a valid shell phrase: {exc}"
            ) from exc
        if not phrase_tokens:
            raise PolicyError(f"Gate {gate_id!r}: {field} phrase {phrase!r} has no tokens to match.")
        for token in phrase_tokens:
            if _double_star_segment_count(token) > _MAX_DOUBLE_STAR_PER_GLOB:
                raise PolicyError(
                    f"Gate {gate_id!r}: {field} phrase {phrase!r} has a path glob {token!r} that uses '**' "
                    f"as its own path segment more than {_MAX_DOUBLE_STAR_PER_GLOB} time(s)."
                )
    return phrases


def _parse_priority(gate_id: str, raw: dict[str, Any]) -> int:
    if "priority" not in raw:
        return 0
    value = raw["priority"]
    # `isinstance(True, int)` is True, and `priority: true` is a mistake
    # rather than a request for 1.
    if not isinstance(value, int) or isinstance(value, bool):
        raise PolicyError(f"Gate {gate_id!r}: 'priority' must be an integer, got {value!r}.")
    return value


def _parse_accept_warnings(gate_id: str, gate_type: str, raw: dict[str, Any]) -> tuple[WarningCode, ...]:
    if "accept_warnings" not in raw:
        return ()
    value = raw["accept_warnings"]
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise PolicyError(f"Gate {gate_id!r}: 'accept_warnings' must be a non-empty list of warning codes.")
    codes: list[WarningCode] = []
    for item in dict.fromkeys(value):
        try:
            code = WarningCode(item)
        except ValueError:
            raise PolicyError(
                f"Gate {gate_id!r}: {item!r} is not a warning code. "
                f"A {gate_type!r} gate can draw: {_drawn_codes(gate_type)}."
            ) from None
        if gate_type not in code.gate_types:
            raise PolicyError(
                f"Gate {gate_id!r} (type {gate_type!r}) cannot draw the warning {item!r}. "
                f"This type can draw: {_drawn_codes(gate_type)}."
            )
        codes.append(code)
    return tuple(codes)


def _drawn_codes(gate_type: str) -> str:
    return ", ".join(sorted(code.value for code in WarningCode if gate_type in code.gate_types))


def _parse_runs(gate_id: str, gate_type: str, raw: dict[str, Any]) -> list[str]:
    """An empty `runs` list is rejected because it means a gate that can never fire."""
    legal = _LEGAL_RUNS_BY_GATE_TYPE[gate_type]
    value = raw.get("runs")
    if isinstance(value, str):
        candidates = [value] if value else []
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        candidates = list(dict.fromkeys(value))
    else:
        candidates = []
    if not candidates:
        raise PolicyError(
            f"Gate {gate_id!r} (type {gate_type!r}) needs a non-empty 'runs', "
            f"naming when it runs and what it sees there. Legal for this type: {', '.join(legal)}."
        )
    unsupported = [item for item in candidates if item not in legal]
    if unsupported:
        raise PolicyError(
            f"Gate {gate_id!r} (type {gate_type!r}) cannot run at {', '.join(unsupported)}. "
            f"Legal for this type: {', '.join(legal)}."
        )
    return candidates


def _parse_gate(raw: Any) -> GateSpec:
    if not isinstance(raw, dict):
        raise PolicyError(f"Each entry under 'gates' must be a mapping, got {type(raw).__name__}.")

    gate_id = raw.get("id")
    if not isinstance(gate_id, str) or not gate_id:
        raise PolicyError(f"Gate is missing a non-empty 'id': {raw!r}")
    if len(gate_id) > MAX_GATE_ID_LENGTH:
        raise PolicyError(f"Gate id {gate_id!r} is longer than {MAX_GATE_ID_LENGTH} characters.")

    gate_type = raw.get("type")
    # isinstance first: `in` on a set hashes its argument, and a submitted unhashable type such as
    # `type: []` would raise.
    if not isinstance(gate_type, str) or gate_type not in _SUPPORTED_GATE_TYPES:
        raise PolicyError(
            f"Gate {gate_id!r} has unsupported type {gate_type!r}. "
            f"Supported in this build: {', '.join(sorted(_SUPPORTED_GATE_TYPES))}."
        )
    _require_fields(raw, _GATE_FIELDS_BY_TYPE[gate_type], f"gate {gate_id!r}")

    enforcement = raw.get("enforcement")
    if not isinstance(enforcement, str) or enforcement not in _SUPPORTED_ENFORCEMENTS:
        raise PolicyError(
            f"Gate {gate_id!r} has invalid enforcement {enforcement!r}. "
            f"Must be one of: {', '.join(sorted(_SUPPORTED_ENFORCEMENTS))}."
        )
    if gate_type == "judge" and enforcement not in _JUDGE_ENFORCEMENTS:
        raise PolicyError(
            f"Gate {gate_id!r} (type 'judge') must use enforcement: "
            f"{', '.join(sorted(_JUDGE_ENFORCEMENTS))}. A model verdict can never block a required gate."
        )
    enforcement_value = cast(Enforcement, enforcement)

    message = raw.get("message", "")
    if not isinstance(message, str):
        raise PolicyError(f"Gate {gate_id!r}: 'message' must be a string.")
    message = message.strip()

    runs = tuple(cast(list[RunsAt], _parse_runs(gate_id, gate_type, raw)))
    accept_warnings = _parse_accept_warnings(gate_id, gate_type, raw)

    if gate_type == "path":
        forbidden = _parse_glob_list(gate_id, "forbidden", _require_string_list(raw, "forbidden", gate_id, gate_type))
        return PathGate(
            id=gate_id,
            runs=runs,
            enforcement=enforcement_value,
            forbidden=tuple(forbidden),
            message=message,
            accept_warnings=accept_warnings,
        )

    if gate_type == "command":
        forbidden = _parse_phrase_list(gate_id, "forbidden", _require_string_list(raw, "forbidden", gate_id, gate_type))
        return CommandGate(
            id=gate_id,
            runs=runs,
            enforcement=enforcement_value,
            forbidden=tuple(forbidden),
            message=message,
            accept_warnings=accept_warnings,
        )

    if gate_type == "command_if_changed":
        when_changed = _parse_glob_list(
            gate_id, "when_changed", _require_string_list(raw, "when_changed", gate_id, gate_type)
        )
        require = _parse_phrase_list(gate_id, "require", _require_string_list(raw, "require", gate_id, gate_type))
        return CommandIfChangedGate(
            id=gate_id,
            runs=runs,
            enforcement=enforcement_value,
            when_changed=tuple(when_changed),
            require=tuple(require),
            message=message,
            accept_warnings=accept_warnings,
        )

    if gate_type == "verifier":
        verifier = raw.get("verifier")
        if not isinstance(verifier, str) or not verifier.strip():
            raise PolicyError(f"Gate {gate_id!r} (type 'verifier') needs a non-empty 'verifier'.")
        if len(verifier) > _MAX_VERIFIER_LENGTH:
            raise PolicyError(f"Gate {gate_id!r}: verifier is longer than {_MAX_VERIFIER_LENGTH} characters.")
        if verifier.startswith("/"):
            raise PolicyError(f"Gate {gate_id!r}: verifier {verifier!r} must be a repo-relative path, not absolute.")
        if "\x00" in verifier:
            raise PolicyError(f"Gate {gate_id!r}: verifier {verifier!r} contains a NUL byte.")
        check_when_changed: list[str] = []
        if "when_changed" in raw:
            check_when_changed = _parse_glob_list(
                gate_id, "when_changed", _require_string_list(raw, "when_changed", gate_id, gate_type)
            )
        return VerifierGate(
            id=gate_id,
            runs=runs,
            enforcement=enforcement_value,
            verifier=verifier,
            when_changed=tuple(check_when_changed),
            priority=_parse_priority(gate_id, raw),
            message=message,
            accept_warnings=accept_warnings,
        )

    rubric = raw.get("rubric")
    if not isinstance(rubric, str) or not rubric.strip():
        raise PolicyError(f"Gate {gate_id!r} (type 'judge') needs a non-empty 'rubric'.")
    if len(rubric.encode("utf-8")) > _MAX_RUBRIC_BYTES:
        raise PolicyError(f"Gate {gate_id!r}: rubric is larger than {_MAX_RUBRIC_BYTES} bytes.")
    judge_when_changed: list[str] = []
    if "when_changed" in raw:
        judge_when_changed = _parse_glob_list(
            gate_id, "when_changed", _require_string_list(raw, "when_changed", gate_id, gate_type)
        )
    judge_cli: tuple[str, ...] | None = None
    if "judge_cli" in raw:
        raw_judge_cli = raw["judge_cli"]
        if isinstance(raw_judge_cli, str):
            candidates = [raw_judge_cli] if raw_judge_cli else []
        elif isinstance(raw_judge_cli, list) and all(isinstance(item, str) for item in raw_judge_cli):
            candidates = list(dict.fromkeys(raw_judge_cli))
        else:
            candidates = []
        if not candidates:
            raise PolicyError(
                f"Gate {gate_id!r} (type 'judge'): 'judge_cli' must be a non-empty string or list of strings."
            )
        unsupported = [item for item in candidates if item not in _SUPPORTED_JUDGE_CLIS]
        if unsupported:
            raise PolicyError(
                f"Gate {gate_id!r}: judge_cli entries {unsupported!r} are not supported. "
                f"Supported in this build: {', '.join(sorted(_SUPPORTED_JUDGE_CLIS))}."
            )
        judge_cli = tuple(candidates)
    return JudgeGate(
        id=gate_id,
        runs=runs,
        enforcement=cast(Literal["advisory"], enforcement_value),
        rubric=rubric,
        when_changed=tuple(judge_when_changed),
        judge_cli=judge_cli,
        priority=_parse_priority(gate_id, raw),
        message=message,
        accept_warnings=accept_warnings,
    )


def parse_policy(raw_yaml: str, *, source: str) -> PolicySpec:
    if raw_yaml.startswith("\ufeff"):
        raw_yaml = raw_yaml[1:]
    try:
        encoded = raw_yaml.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise PolicyError(f"{source} is not valid UTF-8 text.") from exc
    if len(encoded) > MAX_POLICY_BYTES:
        raise PolicyError(f"{source} is larger than {MAX_POLICY_BYTES} bytes.")

    document = _load_policy_document(raw_yaml, source)
    if not isinstance(document, dict):
        raise PolicyError(f"{source} must contain a YAML mapping at the top level.")
    _require_fields(document, _TOP_LEVEL_FIELDS, source)

    schema_version = document.get("schema_version")
    if not isinstance(schema_version, str) or schema_version not in _SUPPORTED_SCHEMA_VERSIONS:
        raise PolicyError(
            f"{source} has unsupported schema_version {schema_version!r}. "
            f"Supported: {', '.join(sorted(_SUPPORTED_SCHEMA_VERSIONS))}."
        )

    policy_block = document.get("policy")
    if not isinstance(policy_block, dict):
        raise PolicyError(f"{source} is missing a 'policy' mapping.")
    _require_fields(policy_block, _POLICY_FIELDS, f"{source} 'policy' block")
    policy_id = policy_block.get("id")
    if not isinstance(policy_id, str) or not policy_id:
        raise PolicyError(f"{source} 'policy.id' must be a non-empty string.")

    raw_gates = document.get("gates")
    if not isinstance(raw_gates, list) or not raw_gates:
        raise PolicyError(f"{source} must declare at least one gate under 'gates'.")

    gates = [_parse_gate(raw_gate) for raw_gate in raw_gates]
    seen_ids = set()
    for gate in gates:
        if gate.id in seen_ids:
            raise PolicyError(f"{source} declares gate id {gate.id!r} more than once.")
        seen_ids.add(gate.id)

    return PolicySpec(schema_version=schema_version, policy_id=policy_id, gates=tuple(gates))


@dataclass(frozen=True, slots=True)
class PolicyFile:
    """`name` is for a reader, not resolution; `gate_id_prefix` goes before every gate ID the file
    declares so files with different owners cannot collide.
    """

    name: str
    body: str
    gate_id_prefix: str = ""


def parse_policy_file(file: PolicyFile) -> PolicySpec:
    spec = parse_policy(file.body, source=file.name)
    if not file.gate_id_prefix:
        return spec
    gates = tuple(replace(gate, id=f"{file.gate_id_prefix}{gate.id}") for gate in spec.gates)
    for gate in gates:
        if len(gate.id) > MAX_GATE_ID_LENGTH:
            raise PolicyError(
                f"{file.name}: gate id {gate.id!r} is longer than {MAX_GATE_ID_LENGTH} characters with its prefix."
            )
    return replace(spec, gates=gates)


def compose_policy(files: Sequence[PolicyFile], *, policy_id: str) -> PolicySpec:
    """Gate ids must be unique across the composed set and every file must declare the same
    `schema_version`; neither rule is last-one-wins.
    """
    if not files:
        raise PolicyError(f"{policy_id} composes no guardrail files.")
    if len(files) > MAX_POLICY_FILES:
        raise PolicyError(
            f"{policy_id} composes {len(files)} guardrail files, over the {MAX_POLICY_FILES} limit. "
            "Group related gates into fewer files."
        )

    parsed = [(file, parse_policy_file(file)) for file in files]
    schema_file, first = parsed[0]
    for file, spec in parsed[1:]:
        if spec.schema_version != first.schema_version:
            raise PolicyError(
                f"{file.name} declares schema_version {spec.schema_version!r} but {schema_file.name} "
                f"declares {first.schema_version!r}. Every file of one composed guardrail must agree."
            )

    gates: list[GateSpec] = []
    gate_sources: dict[str, str] = {}
    for file, spec in parsed:
        for gate in spec.gates:
            if gate.id in gate_sources:
                raise PolicyError(
                    f"Gate id {gate.id!r} is declared in both {gate_sources[gate.id]} and {file.name}. "
                    "A gate id is unique across the whole composed guardrail."
                )
            gate_sources[gate.id] = file.name
            gates.append(gate)

    return PolicySpec(
        schema_version=first.schema_version,
        policy_id=policy_id,
        gates=tuple(gates),
        gate_sources=MappingProxyType(gate_sources if len(files) > 1 else {}),
    )
