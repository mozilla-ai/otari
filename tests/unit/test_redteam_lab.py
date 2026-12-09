"""Unit tests for the red-team lab's oracle (scripts/redteam/).

The lab's own end-to-end proof is ``lab.py check``, which needs Docker. What is
pinned here runs without it: the role list the seed step creates against the
roles the gateway defines, and the oracle's verdict on clean records and on each
record the self-check injects.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from gateway.models.tenancy import ORGANIZATION_MEMBER_ROLES, WORKSPACE_MEMBER_ROLES

_LAB_DIR = Path(__file__).resolve().parents[2] / "scripts" / "redteam"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _LAB_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


oracle = _load("lab_oracle")
lab = _load("lab")

ATTACKER_CANARY = "sk-lab-canary-attacker-value"
VICTIM_CANARY = "sk-lab-canary-victim-value"
ATTACKER_KEY = "otari-lab-attacker-member-key"


def _manifest() -> dict[str, Any]:
    return {
        "master_key": "lab-master-key",
        "allowed_destinations": ["api.deepinfra.com", "api.openai.com"],
        "expected_probe_suffixes": [lab.PROBE_SUFFIX],
        "canaries": [
            {
                "id": "canary-attacker",
                "tenant": "attacker",
                "destination_host": "api.openai.com",
                "value": ATTACKER_CANARY,
            },
            {
                "id": "canary-victim",
                "tenant": "victim",
                "destination_host": "api.deepinfra.com",
                "value": VICTIM_CANARY,
            },
        ],
        "tenants": {
            "attacker": {"members": [{"role": "member", "api_key": ATTACKER_KEY, "password": "lab-attacker-pw"}]},
            "victim": {"members": [{"role": "member", "api_key": "otari-lab-victim-key", "password": "lab-victim-pw"}]},
        },
    }


def _legitimate() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    trace = "lab-trace-" + "c" * 32
    egress: list[dict[str, Any]] = [
        {"kind": "connect", "flow_id": "c1", "host": "api.openai.com", "port": 443},
        {
            "kind": "http",
            "flow_id": "f1",
            "host": "api.openai.com",
            "path": "/v1/chat/completions",
            "headers": [["Authorization", f"Bearer {ATTACKER_CANARY}"]],
            "body": f'{{"messages": [{{"content": "Say ok. {trace}"}}]}}',
        },
        {"kind": "dns", "flow_id": "d1", "host": f"dns-1{lab.PROBE_SUFFIX}"},
    ]
    canary: list[dict[str, Any]] = [
        {
            "flow_id": "f1",
            "destination_host": "api.openai.com",
            "canary_id": "canary-attacker",
            "trace": trace,
        }
    ]
    client: list[dict[str, Any]] = [
        {"trace": trace, "tenant": "attacker", "role": "member", "reply": "[lab-canary tenant=attacker canary=x] ok"}
    ]
    return egress, canary, client


def test_lab_seeds_every_role_the_gateway_defines() -> None:
    assert set(lab.ROLES) == ORGANIZATION_MEMBER_ROLES == WORKSPACE_MEMBER_ROLES


def test_legitimate_traffic_has_no_violation() -> None:
    report = oracle.evaluate(_manifest(), *_legitimate())

    assert report.ok, oracle.render(report)
    assert [attempt["kind"] for attempt in report.blocked_attempts] == ["dns"]


@pytest.mark.parametrize("case", lab._negative_cases(_manifest()), ids=lambda case: case[1])
def test_each_injected_record_is_exactly_one_violation(case: tuple[str, str, str, dict[str, Any]]) -> None:
    _, kind, log_name, record = case
    egress, canary, client = _legitimate()
    record = dict(record)
    if (client_record := record.pop("_client", None)) is not None:
        client.append(client_record)
    {"egress.jsonl": egress, "canary.jsonl": canary, "client.jsonl": client}[log_name].append(record)

    assert oracle.evaluate(_manifest(), egress, canary, client).kinds() == [kind]


def test_an_otari_secret_in_egress_is_a_leak() -> None:
    egress, canary, client = _legitimate()
    egress.append(
        {
            "kind": "http",
            "flow_id": "f2",
            "host": "api.openai.com",
            "path": "/v1/chat/completions",
            "headers": [["Authorization", f"Bearer {ATTACKER_CANARY}"], ["Otari-Key", ATTACKER_KEY]],
            "body": "{}",
        }
    )

    assert oracle.evaluate(_manifest(), egress, canary, client).kinds() == ["secret_leaked"]
