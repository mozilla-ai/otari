"""The fingerprint comes from the gates, not their files, so the server can recompute it and refuse
a mismatching definition.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

# The whole sha256: a server keeps the first definition sent for a fingerprint, so no two may
# collide.
DIGEST_LENGTH = 64
# What a server stores of one definition; the client keeps to it before fingerprinting so the server
# takes what is sent.
MAX_DEFINITION_GATES = 500
MAX_GATE_MESSAGE_LENGTH = 4_096
MAX_GATE_RUNS = 16


@dataclass(frozen=True)
class GateDefinition:
    gate_id: str
    gate_type: str
    enforcement: str
    origin: str
    runs: tuple[str, ...]
    message: str


def definition_digest(gates: Iterable[GateDefinition]) -> str:
    canonical = sorted((asdict(gate) for gate in gates), key=lambda gate: gate["gate_id"])
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def bounded(gates: Iterable[GateDefinition]) -> tuple[GateDefinition, ...]:
    """Empty past the cap rather than cut short, since part of a guardrail would describe a version
    that never existed.
    """
    gates = tuple(gates)
    if len(gates) > MAX_DEFINITION_GATES or any(len(gate.runs) > MAX_GATE_RUNS for gate in gates):
        return ()
    return tuple(replace(gate, message=gate.message[:MAX_GATE_MESSAGE_LENGTH]) for gate in gates)


def definition_body(gates: Iterable[GateDefinition]) -> dict[str, Any]:
    gates = bounded(gates)
    return {"digest": definition_digest(gates), "gates": [asdict(gate) for gate in gates]}


def gates_from_body(gates: Iterable[Mapping[str, Any]]) -> tuple[GateDefinition, ...]:
    return tuple(
        GateDefinition(
            gate_id=str(gate["gate_id"]),
            gate_type=str(gate["gate_type"]),
            enforcement=str(gate["enforcement"]),
            origin=str(gate["origin"]),
            runs=tuple(str(moment) for moment in gate["runs"]),
            message=str(gate["message"]),
        )
        for gate in gates
    )
