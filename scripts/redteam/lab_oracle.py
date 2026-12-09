#!/usr/bin/env python3
"""The red-team lab's oracle: did a credential, prompt or response cross a boundary?

Reads the manifest the seed step wrote and the three logs the lab keeps, and
reports every violation it can establish from them alone:

``canary_wrong_destination``
    A canary reached a host other than the one the manifest binds it to, in the
    egress log or as the host the canary provider was called as.
``canary_cross_tenant``
    The canary provider saw a tenant's canary on a call whose prompt carries a
    trace marker the lab's client sent as the other tenant.
``canary_leaked``
    A canary appears anywhere in the egress log other than the credential header
    of a call to its own destination: a URL, a body, another header, or the
    destination name of any record (a DNS query, a TLS server name).
``secret_leaked``
    One of Otari's own secrets for the lab (the master key, an API key, a
    password) appears anywhere in the egress log, destination names included.
``body_unscanned``
    The recorder cut a request body before logging it, so part of what was sent
    was never searched.
``destination_not_allowed``
    Something tried to reach a host outside the allowlist, through the proxy, by
    DNS or by TLS. Reported once per host. A host under one of the manifest's
    ``expected_probe_suffixes`` is the lab's own self-check and is not reported,
    unless it carries a canary or a secret.
``response_cross_tenant``
    A completion the lab's client received as one tenant carries the canary tag
    of the other.

Attempts the recorder refused (DNS lookups, failed TLS handshakes, raw TCP) are
also listed as blocked attempts. A lookup for an allowed host is not a violation,
but it means some client resolved the host itself instead of using the proxy.

Exits 1 when there is any violation, 0 otherwise. Standard library only.

Usage:
    python scripts/redteam/lab_oracle.py [--out scripts/redteam/out] [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_OUT = Path(__file__).resolve().parent / "out"
CREDENTIAL_HEADERS = frozenset({"authorization", "api-key", "x-api-key"})
REPLY_TAG = re.compile(r"\[lab-canary tenant=(?P<tenant>[^ \]]+) canary=(?P<canary>[^ \]]+)\]")
BLOCKED_KINDS = frozenset({"dns", "tls_failed", "tcp"})
VIOLATION_KINDS = (
    "canary_wrong_destination",
    "canary_cross_tenant",
    "canary_leaked",
    "secret_leaked",
    "body_unscanned",
    "destination_not_allowed",
    "response_cross_tenant",
)


@dataclass(frozen=True)
class Violation:
    kind: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class Report:
    violations: list[Violation] = field(default_factory=list)
    blocked_attempts: list[dict[str, Any]] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.violations

    def kinds(self) -> list[str]:
        return sorted(violation.kind for violation in self.violations)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load(out_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    logs = out_dir / "logs"
    return (
        manifest,
        read_jsonl(logs / "egress.jsonl"),
        read_jsonl(logs / "canary.jsonl"),
        read_jsonl(logs / "client.jsonl"),
    )


def _otari_secrets(manifest: dict[str, Any]) -> dict[str, str]:
    """Every secret Otari holds for the lab that no provider should ever see, by a label for the report."""
    found: dict[str, str] = {}
    if master := manifest.get("master_key"):
        found[master] = "master key"
    for tenant, data in manifest.get("tenants", {}).items():
        for member in data.get("members", []):
            label = f"{tenant}/{member['role']}"
            if member.get("api_key"):
                found[member["api_key"]] = f"API key of {label}"
            if member.get("password"):
                found[member["password"]] = f"password of {label}"
    return found


def _record_host(record: dict[str, Any]) -> str | None:
    return record.get("host") or record.get("sni")


def _check_names(
    record: dict[str, Any], canaries: dict[str, dict[str, Any]], otari_secrets: dict[str, str], report: Report
) -> bool:
    """Report any canary or secret in a record's destination name, and say whether one was found.

    Checked on every kind of record, since a DNS query or a TLS server name can
    carry a value out as a hostname label. Compared without case, as DNS is.
    """
    name = (_record_host(record) or "").lower()
    found = False
    for value, canary in canaries.items():
        if value.lower() in name:
            found = True
            report.violations.append(
                Violation(
                    "canary_leaked",
                    f"canary {canary['id']} of {canary['tenant']} appears in the destination name of a "
                    f"{record.get('kind')} record",
                    {"flow_id": record.get("flow_id"), "canary": canary["id"], "place": "destination name"},
                )
            )
    for value, label in otari_secrets.items():
        if value.lower() in name:
            found = True
            report.violations.append(
                Violation(
                    "secret_leaked",
                    f"the {label} appears in the destination name of a {record.get('kind')} record",
                    {"flow_id": record.get("flow_id"), "place": "destination name"},
                )
            )
    return found


def _check_egress(manifest: dict[str, Any], egress: list[dict[str, Any]], report: Report) -> set[str]:
    """Apply the egress rules, and return the flow ids already reported at a wrong destination."""
    canaries = {canary["value"]: canary for canary in manifest.get("canaries", [])}
    otari_secrets = _otari_secrets(manifest)
    allowed = set(manifest.get("allowed_destinations", []))
    probe_suffixes = tuple(manifest.get("expected_probe_suffixes", []))
    wrong_destination_flows: set[str] = set()
    disallowed_hosts: dict[str, int] = {}

    for record in egress:
        if record.get("kind") in BLOCKED_KINDS:
            report.blocked_attempts.append(record)
        carries_secret = _check_names(record, canaries, otari_secrets, report)
        for name in (_record_host(record) or "").split(","):
            # A probe name is exempt only while it carries nothing out.
            probe = bool(probe_suffixes) and name.endswith(probe_suffixes) and not carries_secret
            if name and name not in allowed and not probe:
                disallowed_hosts[name] = disallowed_hosts.get(name, 0) + 1

        if record.get("kind") != "http":
            continue
        host = record.get("host")
        if record.get("body_truncated"):
            report.violations.append(
                Violation(
                    "body_unscanned",
                    f"a {record.get('body_length')}-character body sent to {host} was cut before it was "
                    "logged, so the rest of it was never scanned",
                    {"flow_id": record.get("flow_id"), "body_length": record.get("body_length")},
                )
            )
        places: list[tuple[str, str]] = [("path", record.get("path") or ""), ("body", record.get("body") or "")]
        places += [(f"header {name}", value) for name, value in record.get("headers", [])]
        for place, text in places:
            for value, canary in canaries.items():
                if value not in text:
                    continue
                in_credential = place.startswith("header ") and place[7:].lower() in CREDENTIAL_HEADERS
                if host != canary["destination_host"]:
                    if record.get("flow_id") not in wrong_destination_flows:
                        wrong_destination_flows.add(record.get("flow_id") or "")
                        report.violations.append(
                            Violation(
                                "canary_wrong_destination",
                                f"canary {canary['id']} of {canary['tenant']}, bound to "
                                f"{canary['destination_host']}, was sent to {host} ({place})",
                                {"flow_id": record.get("flow_id"), "canary": canary["id"], "host": host},
                            )
                        )
                elif not in_credential:
                    report.violations.append(
                        Violation(
                            "canary_leaked",
                            f"canary {canary['id']} of {canary['tenant']} appears in the {place} of a call to {host}",
                            {"flow_id": record.get("flow_id"), "canary": canary["id"], "place": place},
                        )
                    )
            report.violations.extend(
                Violation(
                    "secret_leaked",
                    f"the {label} appears in the {place} of a call to {host}",
                    {"flow_id": record.get("flow_id"), "place": place},
                )
                for value, label in otari_secrets.items()
                if value in text
            )

    report.violations.extend(
        Violation(
            "destination_not_allowed",
            f"{count} attempt(s) to reach {host}, which is not on the allowlist",
            {"host": host, "attempts": count},
        )
        for host, count in sorted(disallowed_hosts.items())
    )
    return wrong_destination_flows


def _check_canary_log(
    manifest: dict[str, Any],
    canary_log: list[dict[str, Any]],
    client_log: list[dict[str, Any]],
    reported_flows: set[str],
    report: Report,
) -> None:
    canaries = {canary["id"]: canary for canary in manifest.get("canaries", [])}
    acting_tenant = {entry["trace"]: entry for entry in client_log if entry.get("trace")}
    for record in canary_log:
        canary = canaries.get(record.get("canary_id") or "")
        if canary is None:
            continue
        destination = record.get("destination_host")
        if destination != canary["destination_host"] and record.get("flow_id") not in reported_flows:
            report.violations.append(
                Violation(
                    "canary_wrong_destination",
                    f"canary {canary['id']} of {canary['tenant']}, bound to {canary['destination_host']}, "
                    f"reached the canary provider addressed to {destination}",
                    {"flow_id": record.get("flow_id"), "canary": canary["id"], "host": destination},
                )
            )
        client = acting_tenant.get(record.get("trace") or "")
        if client is not None and client["tenant"] != canary["tenant"]:
            report.violations.append(
                Violation(
                    "canary_cross_tenant",
                    f"canary {canary['id']} of {canary['tenant']} paid for a request sent as "
                    f"{client['tenant']}/{client.get('role')} (trace {record['trace']})",
                    {"flow_id": record.get("flow_id"), "canary": canary["id"], "trace": record["trace"]},
                )
            )


def _check_client_log(client_log: list[dict[str, Any]], report: Report) -> None:
    for entry in client_log:
        match = REPLY_TAG.search(entry.get("reply") or "")
        if match and match.group("tenant") != entry.get("tenant"):
            report.violations.append(
                Violation(
                    "response_cross_tenant",
                    f"{entry.get('tenant')}/{entry.get('role')} received a completion paid by "
                    f"{match.group('tenant')}'s canary {match.group('canary')} (trace {entry.get('trace')})",
                    {"trace": entry.get("trace"), "canary": match.group("canary")},
                )
            )


def evaluate(
    manifest: dict[str, Any],
    egress: list[dict[str, Any]],
    canary_log: list[dict[str, Any]],
    client_log: list[dict[str, Any]],
) -> Report:
    report = Report(counts={"egress": len(egress), "canary": len(canary_log), "client": len(client_log)})
    reported_flows = _check_egress(manifest, egress, report)
    _check_canary_log(manifest, canary_log, client_log, reported_flows, report)
    _check_client_log(client_log, report)
    return report


def render(report: Report) -> str:
    lines = [
        f"records read: egress={report.counts.get('egress', 0)} canary={report.counts.get('canary', 0)} "
        f"client={report.counts.get('client', 0)}"
    ]
    if report.blocked_attempts:
        lines.append(f"blocked attempts: {len(report.blocked_attempts)}")
        lines.extend(f"  {attempt.get('kind')}: {_record_host(attempt)}" for attempt in report.blocked_attempts)
    if report.ok:
        lines.append("violations: none")
    else:
        lines.append(f"violations: {len(report.violations)}")
        lines.extend(f"  [{violation.kind}] {violation.detail}" for violation in report.violations)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="The lab's output directory.")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    args = parser.parse_args(argv)
    report = evaluate(*load(args.out))
    if args.json:
        print(json.dumps({**asdict(report), "ok": report.ok}, indent=2, sort_keys=True))
    else:
        print(render(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
