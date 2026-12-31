"""Seed the smoke gateway with three people to sign in as, once.

Run by ``run.sh`` after the gateway answers ``/health``. Standard library
only, so it runs on any host with Python 3. Idempotent by way of the marker
``run.sh`` writes after a successful seed; ``--reset`` clears it with the
database.

What it makes:

- **Platform admin.** The bootstrap operator, claimed with an email and a
  password. Deployment-wide standing: Settings, the catalog and price controls
  on Providers, Accounts, every provider. The master key stays the API
  credential.
- **Org admin.** ``Acme``, a second organization, with an admin who can set
  Acme's rate overrides, provider keys, members and budgets but not the
  deployment's.
- **Member.** A plain member of Acme: reads the catalog at Acme's rates,
  makes their own API keys, sees their own usage.

Both Acme people are invited by mail, sign up from that link, sign in and
accept, which is the path a real invitee walks. The mail lands in a file that
``mail_sink.py`` writes.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ["OTARI_BASE"]
MASTER_KEY = os.environ["OTARI_MASTER_KEY"]
MAIL = Path(os.environ["OTARI_MAIL"])
# Set by run.sh, which draws a random one per state directory. No default: this
# password owns the deployment and the gateway listens on the LAN.
PASSWORD = os.environ["OTARI_SMOKE_PASSWORD"]

OPERATOR = "operator@otari.local"
ACME_ADMIN = "admin@acme.local"
ACME_MEMBER = "member@acme.local"

_TOKEN = re.compile(r"token=([\w-]+)")


def call(
    method: str,
    path: str,
    body: dict | None = None,
    *,
    auth: bool = True,
    opener: urllib.request.OpenerDirector | None = None,
) -> tuple[int, dict | list | None]:
    """Call the API with the master key, or with neither key nor session where ``auth`` is false.

    ``opener`` carries the session cookie of a person who signed in through it.
    """
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"{BASE}/api{path}", data=data, method=method)
    request.add_header("Content-Type", "application/json")
    if auth:
        request.add_header("Authorization", f"Bearer {MASTER_KEY}")
    try:
        with (opener or urllib.request.build_opener()).open(request, timeout=30) as response:
            raw = response.read()
            return response.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"detail": raw.decode(errors="replace")}


def must(status: int, payload: object, what: str, *ok: int) -> None:
    if status not in (ok or (200, 201)):
        sys.exit(f"seed: {what} failed with {status}: {payload}")


def claim_operator() -> None:
    status, payload = call("PUT", "/v1/auth/password", {"email": OPERATOR, "new_password": PASSWORD})
    # 409 is the operator already claimed on an earlier run with a kept database.
    must(status, payload, "claiming the operator", 200, 409)


def organization_named(name: str) -> str | None:
    status, payload = call("GET", "/v1/organizations/me/memberships?skip=0&limit=100")
    must(status, payload, "listing organizations")
    rows = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
    for row in rows or []:
        organization = row.get("organization", row)
        if organization.get("name") == name:
            return str(organization["id"])
    return None


def ensure_acme() -> tuple[str, str]:
    """Acme's id and the operator's home organization's id."""
    home = organization_named("Default organization")
    acme = organization_named("Acme")
    if acme is None:
        status, payload = call("POST", "/v1/organizations", {"name": "Acme"})
        must(status, payload, "creating Acme")
        acme = str(payload["id"])
    if home is None:
        sys.exit("seed: the default organization is missing")
    return acme, home


def active_workspaces() -> list[str]:
    """The caller's active organization's workspaces, the default one first."""
    status, payload = call("GET", "/v1/workspaces?skip=0&limit=100")
    must(status, payload, "listing workspaces")
    rows = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
    return [str(row["id"]) for row in rows or []]


def member_status(email: str) -> str | None:
    """The status of ``email``'s membership in the active organization, or None if it has none."""
    status, payload = call("GET", "/v1/organizations/me/members?skip=0&limit=100")
    must(status, payload, "listing members")
    rows = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
    for row in rows or []:
        if row.get("email") == email:
            return str(row.get("status"))
    return None


def mailed_token(email: str, after: int) -> str:
    """The token in the first mail to ``email`` past byte ``after`` of the mail file.

    The gateway sends invitations from a job that runs every 30 seconds.
    """
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        with MAIL.open("rb") as handle:
            handle.seek(after)
            mails = handle.read().decode(errors="replace").split("\n---\n")
        for mail in mails[:-1]:
            if f"To: {email}\n" in mail and (match := _TOKEN.search(mail)):
                return match[1]
        time.sleep(0.5)
    sys.exit(f"seed: no invitation for {email} arrived in {MAIL}")


def admit_member(email: str, role: str, workspaces: list[str]) -> None:
    """Invite into the active organization, then sign up, sign in and accept as that person.

    An organization membership alone leaves a person with no workspace, and a
    workspace is where a key, a usage row and the Models page live. The parked
    workspace assignments are applied by the acceptance.
    """
    held = member_status(email)
    if held == "active":
        return
    if held is not None:
        sys.exit(f"seed: {email} is already {held} here from an earlier run; re-run with --reset")
    body = {
        "email": email,
        "role": role,
        "workspace_assignments": [{"workspace_id": workspace_id, "role": role} for workspace_id in workspaces],
    }
    after = MAIL.stat().st_size
    status, payload = call("POST", "/v1/organizations/me/member-invitations", body)
    must(status, payload, f"inviting {email}")
    token = mailed_token(email, after)

    signup = {"email": email, "password": PASSWORD, "terms_accepted": True, "invite": token}
    status, payload = call("POST", "/v1/auth/signup", signup, auth=False)
    must(status, payload, f"signing up {email}")
    status, payload = call("POST", "/v1/invitations/accept", {"token": token}, auth=False, opener=sign_in(email))
    must(status, payload, f"admitting {email}")


def switch_to(organization_id: str) -> tuple[int, dict | list | None]:
    return call("POST", "/v1/organizations/me/switch", {"organization_id": organization_id})


def sign_in(email: str) -> urllib.request.OpenerDirector:
    """An opener that holds ``email``'s session cookie."""
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
    credentials = {"email": email, "password": PASSWORD}
    status, payload = call("POST", "/v1/auth/session", credentials, auth=False, opener=opener)
    must(status, payload, f"signing in {email}")
    return opener


def main() -> None:
    claim_operator()
    acme, home = ensure_acme()
    # Checked, not assumed: a failed switch would leave the next calls acting in
    # the previous organization and put both identities in the wrong one, which
    # the sign-in checks below would still call a success.
    must(*switch_to(acme), "switching to Acme")
    workspaces = active_workspaces()
    admit_member(ACME_ADMIN, "admin", workspaces)
    admit_member(ACME_MEMBER, "member", workspaces)
    must(*switch_to(home), "switching back to the operator's own organization")
    for email in (OPERATOR, ACME_ADMIN, ACME_MEMBER):
        sign_in(email)
    print("seed: operator, Acme admin and member can sign in")


if __name__ == "__main__":
    main()
