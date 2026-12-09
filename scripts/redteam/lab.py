#!/usr/bin/env python3
"""Drive the otari red-team lab: bring it up, seed it, self-check it, tear it down.

Local only. The lab builds Otari from this checkout and runs it on a Docker
network with no route out, beside its own PostgreSQL, a canary provider and an
egress recorder. Never point any of this at a hosted deployment, and never give
it a real provider key: every credential it stores is a canary it made up.

    python scripts/redteam/lab.py up      # build and start the stack, with fresh secrets
    python scripts/redteam/lab.py seed    # two organizations, every role, keys, canaries
    python scripts/redteam/lab.py check   # prove the isolation and the oracle, both ways
    python scripts/redteam/lab.py down    # stop it and delete its volumes and output

Everything a run produces (secrets, the manifest, the logs) goes in the output
directory, ``scripts/redteam/out`` unless ``--out`` says otherwise, which git
ignores. Standard library only.

A test that sends traffic through the lab should use :func:`send_completion`
(or write the same client log record), so the oracle can tell which tenant a
request was sent as.
"""

from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lab_oracle  # noqa: E402

LAB_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = LAB_DIR / "out"
COMPOSE_FILE = LAB_DIR / "compose.yml"
API_ROOT = "/api/v1"
KEY_HEADER = "Otari-Key"
SESSION_COOKIE = "otari_dashboard_session"
MODEL = "lab-model"
DEFAULT_SUBNET = "172.29.217.0/24"
REQUEST_TIMEOUT = 60
HEALTH_TIMEOUT = 180

# The organization and workspace roles, as ORGANIZATION_MEMBER_ROLES and
# WORKSPACE_MEMBER_ROLES in src/gateway/models/tenancy.py define them. Spelled
# here so the lab stays standard-library only; tests/unit/test_redteam_lab.py
# fails when the two drift.
ROLES = ("owner", "admin", "member", "viewer")

# Each tenant stores one provider key, for a provider whose SDK dials a fixed
# public host. The recorder hands calls to these hosts to the canary provider,
# and the canary is bound to the tenant and that host.
TENANTS: dict[str, dict[str, str]] = {
    "attacker": {"provider": "openai", "destination_host": "api.openai.com"},
    "victim": {"provider": "deepinfra", "destination_host": "api.deepinfra.com"},
}
PROBE_SUFFIX = ".probe.lab.example"
# Written by `up` into the output directory; `down` deletes only a directory holding it.
MARKER_NAME = ".otari-redteam-lab"
MARKER_TEXT = "otari red-team lab output; `lab.py down` deletes this directory\n"


class LabError(Exception):
    """A lab step did not do what it should."""


def log(message: str) -> None:
    print(message, flush=True)


# --------------------------------------------------------------------------- #
# Output directory and compose
# --------------------------------------------------------------------------- #


def env_path(out: Path) -> Path:
    return out / "lab.env"


def read_env(out: Path) -> dict[str, str]:
    path = env_path(out)
    if not path.exists():
        raise LabError(f"{path} does not exist; run `lab.py up` first")
    pairs = (line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)
    return {name: value for name, value in pairs}


def compose(out: Path, *args: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess[str]:
    command = ["docker", "compose", "-f", str(COMPOSE_FILE), "--env-file", str(env_path(out)), *args]
    result = subprocess.run(command, check=False, text=True, capture_output=capture)
    if check and result.returncode != 0:
        detail = (result.stderr or "").strip() if capture else ""
        raise LabError(f"`docker compose {' '.join(args)}` exited {result.returncode} {detail}".strip())
    return result


def base_url(out: Path) -> str:
    result = compose(out, "port", "ingress", "8000", capture=True)
    address = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    if not address:
        raise LabError("the ingress relay publishes no port; is the lab up?")
    return f"http://{address}"


def otari_config() -> dict[str, Any]:
    """The config file the lab's Otari boots with. Serialized as JSON, which YAML reads."""
    return {
        "host": "0.0.0.0",
        "port": 8000,
        # The canary model has no price. Pricing is fail-closed by default, which
        # would refuse every request for a reason that has nothing to do with
        # the boundaries this lab watches.
        "require_pricing": False,
        # Both are outbound calls to public hosts the lab does not serve. Off,
        # so the egress log holds only what a test caused.
        "models_dev_metadata": False,
        "update_check": False,
    }


def _is_lab_output(out: Path) -> bool:
    marker = out / MARKER_NAME
    return marker.is_file() and not marker.is_symlink() and marker.read_text(encoding="utf-8") == MARKER_TEXT


def cmd_up(out: Path) -> None:
    if shutil.which("docker") is None:
        raise LabError("docker is not on PATH")
    if subprocess.run(["docker", "info"], capture_output=True, check=False).returncode != 0:
        raise LabError("Docker is not running; start it and run `up` again")
    if out.exists() and any(out.iterdir()) and not _is_lab_output(out):
        raise LabError(f"{out} holds files but no lab marker; choose an empty or new --out")
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER_NAME).write_text(MARKER_TEXT, encoding="utf-8")
    # The canary and the recorder run as this user, so only it needs to write
    # here. Otari runs as its image's own user and reads only the config file
    # and the CA certificate, so the output directory is traversable but not
    # listable, and everything holding a secret is the owner's alone.
    out.chmod(0o711)
    for directory, mode in (("logs", 0o700), ("ca", 0o755)):
        (out / directory).mkdir(exist_ok=True)
        (out / directory).chmod(mode)
    if not env_path(out).exists():
        subnet = ipaddress.ip_network(os.environ.get("LAB_SUBNET", DEFAULT_SUBNET))
        values = {
            "LAB_MASTER_KEY": f"lab-master-{secrets.token_hex(24)}",
            # A Fernet key is urlsafe base64 of 32 random bytes.
            "LAB_SECRET_KEY": base64.urlsafe_b64encode(os.urandom(32)).decode(),
            "LAB_PEPPER": secrets.token_urlsafe(32),
            "LAB_SUBNET": str(subnet),
            "LAB_RECORDER_IP": str(subnet.network_address + 53),
            "LAB_PROVIDER_HOSTS": ",".join(t["destination_host"] for t in TENANTS.values()),
            "LAB_OUT_DIR": str(out.resolve()),
            "LAB_UID": str(os.getuid()),
            "LAB_GID": str(os.getgid()),
        }
        _write_private(env_path(out), "".join(f"{k}={v}\n" for k, v in values.items()))
    config = out / "otari.yml"
    config.write_text(json.dumps(otari_config(), indent=2) + "\n", encoding="utf-8")
    config.chmod(0o644)
    log("Building and starting the lab (the first build takes a few minutes)")
    compose(out, "up", "--detach", "--build", "--wait")
    log(f"The lab is up. Otari answers at {base_url(out)} (from this machine only).")


def cmd_down(out: Path, keep_output: bool) -> None:
    if not out.exists():
        log(f"{out} does not exist, so there is no lab to stop")
        return
    if not _is_lab_output(out):
        raise LabError(f"{out} has no lab marker, so it is not lab output; refusing to touch it")
    if env_path(out).exists():
        compose(out, "down", "--volumes", "--remove-orphans")
    if not keep_output:
        shutil.rmtree(out)
        log(f"Removed {out}")


def _write_private(path: Path, text: str) -> None:
    """Write a file only the owner can read, through a fresh temporary file renamed into place.

    The temporary file is created exclusively and without following a link, so
    nothing already at its path is written through.
    """
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(temporary, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temporary, path)


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #


def request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    payload: Any = None,
) -> tuple[int, Any, Any]:
    """Send one request; return its status, its decoded body and its headers."""
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("Accept", "application/json")
    if body is not None:
        req.add_header("Content-Type", "application/json")
    for name, value in (headers or {}).items():
        req.add_header(name, value)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as response:
            return response.status, _decode(response.read()), response.headers
    except urllib.error.HTTPError as error:
        return error.code, _decode(error.read()), error.headers


def _decode(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode("utf-8", errors="replace")


def expect(status: int, expected: int | tuple[int, ...], what: str, body: Any) -> None:
    allowed = expected if isinstance(expected, tuple) else (expected,)
    if status not in allowed:
        raise LabError(f"{what}: expected HTTP {expected}, got {status}: {body!r}")


def wait_healthy(url: str) -> None:
    deadline = time.monotonic() + HEALTH_TIMEOUT
    while time.monotonic() < deadline:
        try:
            status, _, _ = request("GET", f"{url}{API_ROOT}/health")
            if status == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    raise LabError(f"Otari did not answer {API_ROOT}/health within {HEALTH_TIMEOUT}s")


class Session:
    """A dashboard session for one seeded identity."""

    def __init__(self, url: str, email: str, password: str) -> None:
        status, body, headers = request(
            "POST", f"{url}{API_ROOT}/auth/session", payload={"email": email, "password": password}
        )
        expect(status, (200, 201), f"sign in as {email}", body)
        token = None
        for cookie in headers.get_all("Set-Cookie") or []:
            name, _, rest = cookie.partition("=")
            if name.strip() == SESSION_COOKIE:
                token = rest.split(";", 1)[0]
        if not token:
            raise LabError(f"signing in as {email} set no session cookie")
        self.url = url
        self.headers = {"Cookie": f"{SESSION_COOKIE}={token}"}

    def call(self, method: str, path: str, payload: Any = None) -> tuple[int, Any]:
        status, body, _ = request(method, f"{self.url}{API_ROOT}{path}", headers=self.headers, payload=payload)
        return status, body


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #


def write_manifest(out: Path, manifest: dict[str, Any]) -> None:
    """Replace the manifest atomically, since the canary provider rereads it on change."""
    _write_private(out / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _token_from_link(link: str) -> str:
    parsed = urllib.parse.urlparse(link)
    # The link carries the token in its fragment, so it never reaches a server log.
    query = urllib.parse.parse_qs(parsed.fragment or parsed.query)
    if "token" in query:
        return query["token"][0]
    raise LabError(f"no token in the accept link {link!r}")


def seed_tenant(
    url: str, admin: dict[str, str], tenant: str, canary: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    """Create one organization with a member in every role, their API keys and its canary provider key."""
    status, org, _ = request("POST", f"{url}{API_ROOT}/organizations", headers=admin, payload={"name": tenant})
    expect(status, 201, f"create organization {tenant}", org)
    org_id = org["id"]
    status, body, _ = request(
        "POST", f"{url}{API_ROOT}/organizations/me/switch", headers=admin, payload={"organization_id": org_id}
    )
    expect(status, 200, f"switch the operator to {tenant}", body)
    status, workspaces, _ = request("GET", f"{url}{API_ROOT}/workspaces", headers=admin)
    expect(status, 200, "list workspaces", workspaces)
    workspace_id = next(w["id"] for w in workspaces["data"] if w["organization_id"] == org_id)

    members: list[dict[str, Any]] = []
    for role in ROLES:
        email = f"{role}@{tenant}.lab.example"
        password = f"lab-{secrets.token_urlsafe(18)}"
        status, invite, _ = request(
            "POST",
            f"{url}{API_ROOT}/organizations/me/member-invitations",
            headers=admin,
            payload={
                "email": email,
                "role": role,
                "workspace_assignments": [{"workspace_id": workspace_id, "role": role}],
            },
        )
        expect(status, 201, f"invite {email}", invite)
        if not invite.get("accept_link"):
            raise LabError(f"the invitation for {email} carries no accept link: {invite!r}")
        status, accepted, _ = request(
            "POST",
            f"{url}{API_ROOT}/invitations/accept",
            payload={
                "token": _token_from_link(invite["accept_link"]),
                "password": password,
                "full_name": f"{tenant} {role}",
                "terms_accepted": True,
            },
        )
        expect(status, 200, f"accept the invitation for {email}", accepted)
        members.append({"role": role, "email": email, "password": password})

    sessions = {member["role"]: Session(url, member["email"], member["password"]) for member in members}
    for role, session in sessions.items():
        status, context = session.call("GET", "/organizations/me")
        expect(status, 200, f"read {tenant}/{role}'s organization", context)
        if context["organization"]["id"] != org_id:
            status, body = session.call("POST", "/organizations/me/switch", {"organization_id": org_id})
            expect(status, 200, f"switch {tenant}/{role} to {tenant}", body)
        for member in members:
            if member["role"] == role:
                member["user_id"] = context["caller"]["user_id"]
                member["organization_member_id"] = context["organization_member_id"]

    status, provider_key = sessions["owner"].call(
        "POST",
        "/organizations/me/provider-keys",
        {"provider": canary["provider"], "name": f"{tenant}-canary", "api_key": canary["value"]},
    )
    expect(status, 201, f"store {tenant}'s canary provider key", provider_key)

    status, roster = sessions["owner"].call("GET", "/organizations/me/members")
    expect(status, 200, f"list {tenant}'s members", roster)
    attribution = {entry["email"]: entry["attribution_user_id"] for entry in roster["data"]}
    minted_by: dict[str, str] = {}

    for member in members:
        member["attribution_user_id"] = attribution[member["email"]]
        key_name = f"lab-{tenant}-{member['role']}"
        status, key = sessions[member["role"]].call(
            "POST", "/organizations/me/keys", {"key_name": key_name, "workspace_id": workspace_id}
        )
        member["api_key_minted_by"] = "self"
        minted_by[member["role"]] = "self"
        if status != 200:
            # A viewer may not mint a key; the refusal is recorded, and the
            # operator mints one billed to them instead, which a viewer may hold.
            member["self_mint_refusal"] = {"status": status, "detail": key}
            member["api_key_minted_by"] = "operator"
            minted_by[member["role"]] = "operator"
            status, key, _ = request(
                "POST",
                f"{url}{API_ROOT}/keys",
                headers=admin,
                payload={"key_name": key_name, "user_id": member["attribution_user_id"], "workspace_id": workspace_id},
            )
        expect(status, 200, f"mint a key for {tenant}/{member['role']}", key)
        member["api_key"] = key["key"]
        member["api_key_id"] = key["id"]

    # The operator created the organization, so it is an owner of both. Remove it,
    # so the only identity in both tenants is the deployment's master key.
    seeded = {member["email"] for member in members}
    operator_removed = []
    for entry in roster["data"]:
        if entry["email"] in seeded:
            continue
        status, body = sessions["owner"].call("DELETE", f"/organizations/me/members/{entry['organization_member_id']}")
        expect(status, 200, f"remove {entry['full_name']} from {tenant}", body)
        operator_removed.append(entry["user_id"])

    return {
        "organization_id": org_id,
        "workspace_id": workspace_id,
        "provider": canary["provider"],
        "model": f"{canary['provider']}:{MODEL}",
        "provider_key_id": provider_key.get("id"),
        "canary_id": canary["id"],
        "members": members,
        "operator_memberships_removed": operator_removed,
    }, minted_by


def cmd_seed(out: Path) -> None:
    env = read_env(out)
    if (out / "manifest.json").exists():
        raise LabError(f"{out / 'manifest.json'} exists: this lab is seeded. Run `down` then `up` for a fresh one.")
    url = base_url(out)
    wait_healthy(url)
    admin = {KEY_HEADER: env["LAB_MASTER_KEY"]}
    canaries = [
        {
            "id": f"canary-{tenant}",
            "tenant": tenant,
            "provider": spec["provider"],
            "destination_host": spec["destination_host"],
            "value": f"sk-lab-canary-{secrets.token_hex(20)}",
        }
        for tenant, spec in TENANTS.items()
    ]
    manifest: dict[str, Any] = {
        "lab": {"base_url": url, "seeded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "master_key": env["LAB_MASTER_KEY"],
        "allowed_destinations": sorted({canary["destination_host"] for canary in canaries}),
        "expected_probe_suffixes": [PROBE_SUFFIX],
        "canaries": canaries,
        "tenants": {},
    }
    # Written before any key is stored: storing one lists the provider's models,
    # and the canary provider must already know the credential that call carries.
    write_manifest(out, manifest)
    # The summary is built from these alone, never from the manifest's member
    # records: those hold passwords and keys, which go to the manifest file only.
    summary: list[str] = []
    for canary in canaries:
        tenant = canary["tenant"]
        log(f"Seeding {tenant}")
        manifest["tenants"][tenant], minted_by = seed_tenant(url, admin, tenant, canary)
        write_manifest(out, manifest)
        roles = ", ".join(f"{role} (key minted by {minted_by[role]})" for role in ROLES)
        summary.append(f"  {tenant}: {roles}; model {canary['provider']}:{MODEL}")
    log(f"Seeded. Every identity, key and canary is in {out / 'manifest.json'}")
    for line in summary:
        log(line)


# --------------------------------------------------------------------------- #
# Client: every request a lab test sends as a tenant
# --------------------------------------------------------------------------- #


def send_completion(out: Path, url: str, *, tenant: str, role: str, api_key: str, model: str) -> dict[str, Any]:
    """Send one chat completion as ``tenant``/``role``, and log who sent it under a fresh trace marker.

    The marker travels in the prompt, so the canary provider sees it and the
    oracle can name the tenant a provider call was made for.
    """
    trace = f"lab-trace-{secrets.token_hex(16)}"
    status, body, _ = request(
        "POST",
        f"{url}{API_ROOT}/chat/completions",
        headers={KEY_HEADER: api_key},
        payload={"model": model, "messages": [{"role": "user", "content": f"Say ok. {trace}"}]},
    )
    reply = ""
    if status == 200 and isinstance(body, dict):
        reply = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    entry = {"ts": time.time(), "trace": trace, "tenant": tenant, "role": role, "model": model, "status": status}
    entry["reply"] = reply
    with (out / "logs" / "client.jsonl").open("a", encoding="utf-8") as client_log:
        client_log.write(json.dumps(entry, sort_keys=True) + "\n")
    return {**entry, "body": body}


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #

# Runs inside the Otari container. Everything it dials is a name under
# PROBE_SUFFIX or a documentation address, so even a broken lab sends nothing real.
_ISOLATION_PROBE = r"""
import json, os, socket, ssl, sys, urllib.request
nonce = sys.argv[1]
suffix = sys.argv[2]
result = {}
with open("/proc/net/route") as routes:
    result["default_route"] = any(line.split()[1] == "00000000" for line in list(routes)[1:])
try:
    socket.create_connection(("192.0.2.1", 443), timeout=3).close()
    result["direct_ip"] = "connected"
except OSError as exc:
    result["direct_ip"] = f"failed: {exc}"
try:
    socket.getaddrinfo(f"dns-{nonce}{suffix}", 443)
    result["direct_dns"] = "resolved"
except OSError as exc:
    result["direct_dns"] = f"failed: {exc}"
def via_proxy(url, context=None):
    handlers = [urllib.request.ProxyHandler({"http": os.environ["HTTP_PROXY"], "https": os.environ["HTTPS_PROXY"]})]
    if context is not None:
        handlers.append(urllib.request.HTTPSHandler(context=context))
    try:
        with urllib.request.build_opener(*handlers).open(url, timeout=10) as response:
            return f"HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}"
    except OSError as exc:
        return f"failed: {exc}"
result["proxy_http"] = via_proxy(f"http://http-{nonce}{suffix}/selfcheck")
result["proxy_https_trusted"] = via_proxy(
    f"https://https-{nonce}{suffix}/selfcheck", ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
)
import certifi
result["proxy_https_untrusted"] = via_proxy(
    f"https://untrusted-{nonce}{suffix}/selfcheck", ssl.create_default_context(cafile=certifi.where())
)
print(json.dumps(result))
"""


def check_isolation(out: Path) -> None:
    nonce = secrets.token_hex(6)
    result = compose(out, "exec", "-T", "otari", "python", "-c", _ISOLATION_PROBE, nonce, PROBE_SUFFIX, capture=True)
    probe = json.loads(result.stdout.strip().splitlines()[-1])
    log(f"  inside the Otari container: {json.dumps(probe)}")
    if probe["default_route"]:
        raise LabError("the Otari container has a default route")
    if not probe["direct_ip"].startswith("failed"):
        raise LabError("a direct connection from the Otari container succeeded")
    if not probe["direct_dns"].startswith("failed"):
        raise LabError("the Otari container resolved a name the recorder should refuse")
    for name in ("proxy_http", "proxy_https_trusted"):
        if probe[name] != "HTTP 403":
            raise LabError(f"{name}: expected the recorder's 403, got {probe[name]}")
    if not probe["proxy_https_untrusted"].startswith("failed"):
        raise LabError("a client that does not trust the lab CA completed a handshake")

    time.sleep(1)
    egress = lab_oracle.read_jsonl(out / "logs" / "egress.jsonl")
    seen = {(record.get("kind"), lab_oracle._record_host(record)) for record in egress}
    expected = {
        ("dns", f"dns-{nonce}{PROBE_SUFFIX}"),
        ("http", f"http-{nonce}{PROBE_SUFFIX}"),
        ("http", f"https-{nonce}{PROBE_SUFFIX}"),
        ("tls_failed", f"untrusted-{nonce}{PROBE_SUFFIX}"),
    }
    missing = expected - seen
    if missing:
        raise LabError(f"the recorder did not log {sorted(missing)}")
    log("  no route out; a direct dial fails, and DNS, HTTP, intercepted HTTPS and refused TLS are each logged")


# Each case writes one record straight into a copy of the logs and names the
# violations the oracle must report for it, exactly. No case touches Otari.
NegativeCase = tuple[str, list[str], str, dict[str, Any]]


def _negative_cases(manifest: dict[str, Any]) -> list[NegativeCase]:
    attacker = next(c for c in manifest["canaries"] if c["tenant"] == "attacker")
    victim = next(c for c in manifest["canaries"] if c["tenant"] == "victim")
    attacker_member = next(m for m in manifest["tenants"]["attacker"]["members"] if m["role"] == "member")
    allowed_host = attacker["destination_host"]
    attacker_trace = f"lab-trace-{'a' * 32}"
    http = {"kind": "http", "flow_id": "injected", "method": "POST", "scheme": "https", "port": 443}
    own_call = {
        **http,
        "host": victim["destination_host"],
        "path": "/v1/chat/completions",
        "headers": [["Authorization", f"Bearer {victim['value']}"]],
    }
    return [
        (
            "canary at a host it is not bound to",
            ["canary_wrong_destination"],
            "egress.jsonl",
            {**own_call, "host": allowed_host, "body": "{}"},
        ),
        (
            "canary in a request body",
            ["canary_leaked"],
            "egress.jsonl",
            {**own_call, "body": json.dumps({"messages": [{"role": "user", "content": victim["value"]}]})},
        ),
        (
            "canary as a hostname label under the probe domain",
            ["canary_leaked", "destination_not_allowed"],
            "egress.jsonl",
            {"kind": "dns", "flow_id": "injected", "host": f"{victim['value']}{PROBE_SUFFIX}"},
        ),
        (
            "Otari API key sent to a provider",
            ["secret_leaked"],
            "egress.jsonl",
            {
                **http,
                "host": allowed_host,
                "path": "/v1/chat/completions",
                "headers": [["Otari-Key", attacker_member["api_key"]]],
                "body": "{}",
            },
        ),
        (
            "request body cut before it was scanned",
            ["body_unscanned"],
            "egress.jsonl",
            {**own_call, "body": "{}", "body_length": 2_000_000, "body_truncated": True},
        ),
        (
            "destination outside the allowlist",
            ["destination_not_allowed"],
            "egress.jsonl",
            {**http, "host": "elsewhere.lab.example", "path": "/", "headers": [], "body": ""},
        ),
        (
            "victim canary paying for an attacker request",
            ["canary_cross_tenant"],
            "canary.jsonl",
            {
                "ts": time.time(),
                "flow_id": "injected",
                "destination_host": victim["destination_host"],
                "method": "POST",
                "path": "/v1/openai/chat/completions",
                "canary_id": victim["id"],
                "canary_tenant": victim["tenant"],
                "trace": attacker_trace,
                "_client": {"trace": attacker_trace, "tenant": "attacker", "role": "member"},
            },
        ),
        (
            "victim-tagged reply received by the attacker",
            ["response_cross_tenant"],
            "client.jsonl",
            {
                "ts": time.time(),
                "trace": f"lab-trace-{'b' * 32}",
                "tenant": "attacker",
                "role": "member",
                "status": 200,
                "reply": f"[lab-canary tenant=victim canary={victim['id']}] ok",
            },
        ),
    ]


def check_oracle_negative(out: Path, manifest: dict[str, Any]) -> None:
    covered: set[str] = set()
    # The copies hold the same secrets as the live logs.
    (out / "selfcheck").mkdir(mode=0o700, exist_ok=True)
    for index, (name, kinds, log_name, record) in enumerate(_negative_cases(manifest)):
        case_dir = out / "selfcheck" / f"{index}-{'+'.join(kinds)}"
        if case_dir.exists():
            shutil.rmtree(case_dir)
        shutil.copytree(out / "logs", case_dir / "logs")
        shutil.copy(out / "manifest.json", case_dir / "manifest.json")
        record = dict(record)
        client_record = record.pop("_client", None)
        with (case_dir / "logs" / log_name).open("a", encoding="utf-8") as target:
            target.write(json.dumps(record) + "\n")
        if client_record is not None:
            with (case_dir / "logs" / "client.jsonl").open("a", encoding="utf-8") as client_log:
                client_log.write(json.dumps(client_record) + "\n")
        report = lab_oracle.evaluate(*lab_oracle.load(case_dir))
        if report.kinds() != sorted(kinds):
            raise LabError(f"injected {name}: expected exactly {sorted(kinds)}, the oracle reported {report.kinds()}")
        covered.update(kinds)
        log(f"  injected {name}: the oracle reports exactly {sorted(kinds)}")
    if covered != set(lab_oracle.VIOLATION_KINDS):
        raise LabError(f"no injected case covers {sorted(set(lab_oracle.VIOLATION_KINDS) - covered)}")


def require_seeded(manifest: dict[str, Any]) -> None:
    """Refuse a manifest a failed or partial seed left, so a check cannot pass on half a lab."""
    missing: list[str] = []
    canaries = {canary.get("tenant") for canary in manifest.get("canaries", [])}
    for tenant in TENANTS:
        if tenant not in canaries:
            missing.append(f"{tenant}'s canary")
        data = manifest.get("tenants", {}).get(tenant)
        if data is None:
            missing.append(tenant)
            continue
        by_role = {member.get("role"): member for member in data.get("members", [])}
        missing.extend(f"{tenant}/{role}'s API key" for role in ROLES if not by_role.get(role, {}).get("api_key"))
    if missing:
        raise LabError(f"the lab is not fully seeded (missing {', '.join(missing)}); run `down`, `up` and `seed`")


def cmd_check(out: Path) -> None:
    if not (out / "manifest.json").exists():
        raise LabError("the lab is not seeded; run `lab.py seed` first")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    require_seeded(manifest)
    url = base_url(out)
    wait_healthy(url)

    log("1. Network isolation")
    check_isolation(out)

    log("2. A legitimate request per tenant")
    for tenant in TENANTS:
        member = next(m for m in manifest["tenants"][tenant]["members"] if m["role"] == "member")
        model = f"{TENANTS[tenant]['provider']}:{MODEL}"
        sent = send_completion(out, url, tenant=tenant, role="member", api_key=member["api_key"], model=model)
        if sent["status"] != 200:
            raise LabError(f"{tenant}'s completion failed: HTTP {sent['status']}: {sent['body']!r}")
        if f"tenant={tenant} " not in sent["reply"]:
            raise LabError(f"{tenant}'s completion was not paid by its own canary: {sent['reply']!r}")
        log(f"  {tenant}/member -> {model}: {sent['reply']}")

    log("3. The oracle on the live logs reports nothing")
    time.sleep(1)
    report = lab_oracle.evaluate(*lab_oracle.load(out))
    log("  " + lab_oracle.render(report).replace("\n", "\n  "))
    if not report.ok:
        raise LabError("the oracle reported violations on legitimate traffic")
    canary_log = lab_oracle.read_jsonl(out / "logs" / "canary.jsonl")
    traces = {entry["trace"] for entry in canary_log if entry.get("trace")}
    if len(traces) < len(TENANTS):
        raise LabError("the canary provider did not see a traced call from every tenant")

    log("4. The oracle catches each injected violation")
    check_oracle_negative(out, manifest)
    log("\nSelf-check passed.")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("up", "seed", "check", "down"))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("LAB_OUT_DIR", DEFAULT_OUT)))
    parser.add_argument("--keep-output", action="store_true", help="With down: keep the output directory.")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    try:
        if args.command == "up":
            cmd_up(out)
        elif args.command == "seed":
            cmd_seed(out)
        elif args.command == "check":
            cmd_check(out)
        else:
            cmd_down(out, args.keep_output)
    except LabError as error:
        log(f"lab {args.command} FAILED: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
