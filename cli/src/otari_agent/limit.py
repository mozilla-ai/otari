"""`otari limit`: read or change the spending limit of the key this machine's tools use.

Lowering a limit, or setting one where there is none, is something the key may do for itself, so it
takes effect at once. Raising it is not: a key that could raise its own limit would not be limited, so
that goes through the same browser approval `otari setup` uses and ends with a new key in the Keychain.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import click
import httpx

from otari_agent import ui
from otari_agent.setup import (
    API_ROOT,
    DEFAULT_EXPIRATION,
    EXPIRATIONS,
    KeyStore,
    SetupError,
    _approve,
    _auth,
    _expiry_for,
    _require_cli_app,
    _resolve_url,
    _revoke,
    _usd,
    claude_router_key,
    update_manifest,
)

EXIT_FAILED = 1
EXIT_DENIED = 3
EXIT_TIMEOUT = 4
EXIT_UNREACHABLE = 5
EXIT_REFUSED = 8
# What a failure says to run next: the command that resolves it.
NEXT_SETUP = "otari setup"
NEXT_STATUS = "otari status"
NEEDS_APPROVAL_CODE = "key_limit_needs_approval"
# The key's limit is a budget others share. It answers 409, never 403, which `_NO_ROUTE` would send to the browser.
SHARED_CODE = "key_limit_shared"
SHARED_MESSAGE = (
    "This key's spending limit is a budget it shares with other keys or members, so only an admin can change it "
    "in the dashboard. Nothing was changed."
)
# A gateway from before the limit route, or a key without the usage:write scope, asks in the browser instead.
_NO_ROUTE = (httpx.codes.FORBIDDEN, httpx.codes.NOT_FOUND, httpx.codes.METHOD_NOT_ALLOWED)
_EPSILON = Decimal("0.0000005")


def _pending_note() -> str:
    """The last paragraph of a detached raise's link, in place of setup's."""
    from otari_agent.setup import APPROVAL_TIMEOUT_SEC  # noqa: PLC0415 - the window is setup's to set

    minutes = APPROVAL_TIMEOUT_SEC // 60
    return (
        "Approve this in the browser. The new limit applies once you approve; run "
        f"{ui.command(NEXT_STATUS)} to see it (the link works for {minutes} minutes)."
    )


class _Unreachable(SetupError):
    """The gateway did not answer, so the address or the connection is what to check."""

    def __init__(self, base: str, detail: str | None = None) -> None:
        super().__init__(
            detail or f"Could not reach Otari at {base}. Check the address and your connection.", reason="unreachable"
        )


@dataclass(frozen=True)
class Cap:
    """The key's own spending limit and what it leaves, in USD."""

    limit: Decimal
    remaining: Decimal

    @property
    def line(self) -> str:
        return f"{_usd(float(self.remaining))} of {_usd(float(self.limit))} left on this key"


@dataclass(frozen=True)
class KeyCheck:
    """Whether the gateway accepts the key, whether it let the key read its own cap, and that cap."""

    works: bool
    readable: bool = False
    cap: Cap | None = None


def _read_cap(client: httpx.Client, base: str, key: str) -> KeyCheck:
    """Ask the gateway about the key and its own cap.

    A 403 is a key without the usage:read scope: it works but cannot say what its cap is. Only a 401 says the key
    is bad; any other answer is the gateway's trouble, which a new key would not fix.
    """
    try:
        response = client.get(f"{base}{API_ROOT}/key/budget", headers=_auth(key))
    except httpx.HTTPError:
        raise _Unreachable(base) from None
    if response.status_code == httpx.codes.OK:
        return KeyCheck(works=True, readable=True, cap=_own_cap(response.json()))
    if response.status_code == httpx.codes.FORBIDDEN:
        return KeyCheck(works=True)
    if response.status_code == httpx.codes.UNAUTHORIZED:
        return KeyCheck(works=False)
    raise _Unreachable(base, f"Otari at {base} answered HTTP {response.status_code}. Try again in a moment.")


def _own_cap(body: Any) -> Cap | None:
    for limit in body.get("limits", []) if isinstance(body, dict) else []:
        if limit.get("scope") == "api_token" and limit.get("limit_usd") is not None:
            return Cap(Decimal(str(limit["limit_usd"])), Decimal(str(limit["remaining_usd"])))
    return None


def _amount(text: str) -> Decimal:
    try:
        amount = Decimal(text.strip().removeprefix("$"))
    except InvalidOperation:
        raise click.BadParameter(f"{text!r} is not an amount in USD, such as 5 or 12.50.") from None
    if not amount.is_finite() or amount <= 0:
        raise click.BadParameter("The limit must be more than $0.")
    return amount


def _figure(amount: Decimal) -> str:
    return f"{amount:f}"


@click.command("limit")
@click.argument("usd", required=False)
@click.option("--url", help="The Otari API address. Default: the one `otari setup` used.")
@click.option("--no-browser", is_flag=True, help="Print the approval link without opening it, when raising a limit.")
@click.option(
    "--expiration",
    default=DEFAULT_EXPIRATION,
    show_default=True,
    type=click.Choice(EXPIRATIONS),
    help="Lifetime to suggest for the new key, when raising a limit.",
)
@click.option(
    "--wait",
    "wait",
    is_flag=True,
    help="Wait here for the approval. Default when stdout is a terminal.",
)
@click.option(
    "--no-wait",
    "no_wait",
    is_flag=True,
    help=(
        "Print the approval link and return; the raise finishes in the background. "
        "Default when stdout is not a terminal."
    ),
)
@click.option("--json", "as_json", is_flag=True, help="Print one JSON object when done. It never contains the key.")
def limit(
    usd: str | None,
    url: str | None,
    no_browser: bool,
    expiration: str,
    wait: bool,
    no_wait: bool,
    as_json: bool,
) -> None:
    """Show the spending limit on this machine's Otari key, or change it.

    With no amount, prints the limit and what is left. Lowering the limit, or setting one where there is
    none, applies at once. Raising it needs your approval in the browser and replaces the key.

    With stdout not a terminal, or with --no-wait, a raise prints the approval link and returns at once;
    the new key is stored in the background, and `otari status` reports the outcome.

    Exit codes: 0 done, 1 not set up or another failure, 2 usage error, 3 approval denied,
    4 approval timed out, 5 Otari unreachable, 8 Otari refused the change.
    """
    try:
        wanted = None if usd is None else _amount(usd)
    except click.BadParameter as error:
        if as_json:
            click.echo(json.dumps(_failure("failed", error.format_message(), "otari limit --help")))
        raise

    def say(text: str = "") -> None:
        # Progress goes to stderr in JSON mode, so stdout stays one object.
        click.echo(text, err=as_json)
        (sys.stderr if as_json else sys.stdout).flush()

    # This process is the background child: it holds the liveness lock and records how it ended.
    waiter = wait and not sys.stdout.isatty()
    if waiter:
        from otari_agent.setup import _busy, _waiter_lock  # noqa: PLC0415 - only the background child holds it

        try:
            _waiter_lock()
        except BlockingIOError:
            busy = _busy()
            failure = _failure("failed", busy.format_message(), str(busy.next))
            click.echo(json.dumps(failure) if as_json else failure["message"], err=not as_json)
            raise click.exceptions.Exit(EXIT_FAILED) from None

    def finish(code: int, result: dict[str, Any], message: str | None = None) -> None:
        from otari_agent.setup import _record_result  # noqa: PLC0415 - only a finished change records

        if waiter:
            from otari_agent.setup import _finish_waiter, _release_waiter_lock  # noqa: PLC0415 - background child

            _release_waiter_lock()
            _finish_waiter(
                ok=code == 0,
                reason=None if code == 0 else str(result.get("reason") or "failed"),
                message=message or str(result.get("message") or "The limit was changed."),
                next=None if code == 0 else str(result.get("next") or NEXT_SETUP),
                op="limit",
            )
        elif code == 0 and result.get("action") in _CHANGES:
            # A change made here replaces whatever a background run last reported.
            _record_result(ok=True, reason=None, message=message or "The limit was changed.", op="limit")
        if as_json:
            click.echo(json.dumps(result))
        elif message:
            click.echo(message, err=code != 0)
        if code:
            raise click.exceptions.Exit(code)

    def fail(code: int, reason: str, lead: str, next_command: str) -> None:
        failure = _failure(reason, lead, next_command)
        finish(code, failure, failure["message"])

    try:
        base = _resolve_url(url)
    except SetupError:
        fail(EXIT_FAILED, "not_set_up", "Not set up.", NEXT_SETUP)
        return
    store = KeyStore(base)
    key = store.load()
    try:
        with httpx.Client(timeout=30, follow_redirects=False) as client:
            check = _read_cap(client, base, key) if key else KeyCheck(works=False)
            if key is None or not check.works:
                lead = "No key is stored for" if key is None else "The stored key no longer works at"
                fail(EXIT_FAILED, "not_set_up", f"{lead} {base}.", NEXT_SETUP)
                return
            assert key is not None  # noqa: S101
            current = check.cap

            if wanted is None:
                if not check.readable:
                    message = "This key may not read its own limit. See it on the dashboard's API keys page."
                    finish(0, {**_result("show", None, None), "limit_known": False}, message)
                    return
                finish(0, _result("show", current, None), current.line if current else "No spending limit on this key.")
                return
            if current is not None and abs(wanted - current.limit) <= _EPSILON:
                finish(
                    0,
                    _result("unchanged", current, current),
                    f"The limit is already {_usd(float(wanted))}. {current.line}.",
                )
                return
            raising = current is not None and wanted > current.limit
            if not raising:
                allowed, applied = _lower(client, base, key, wanted)
                if allowed:
                    action = "set" if current is None else "lowered"
                    verb = "set to" if current is None else "lowered to"
                    if applied is None:
                        # The change was saved, but this deployment lists no limit for the key: it does not enforce one.
                        unenforced = {**_result(action, None, current), "limit_usd": float(wanted), "enforced": False}
                        finish(
                            0,
                            unenforced,
                            f"Limit {verb} {_usd(float(wanted))}, but this Otari does not enforce spending limits "
                            "on this key.",
                        )
                        return
                    finish(0, _result(action, applied, current), f"Limit {verb} {_usd(float(wanted))}. {applied.line}.")
                    return
                say("This key cannot change its own limit, so this needs your approval in the browser.")
            else:
                say(
                    "Raising the limit creates a new key with the new limit and revokes this one. "
                    "Approve it in the browser."
                )
            from otari_agent.setup import _detaches  # noqa: PLC0415 - only an approval can detach

            if _detaches(wait=wait, no_wait=no_wait):
                try:
                    _start_raise_waiter(
                        base=base,
                        amount=_figure(wanted),
                        expiration=expiration,
                        no_browser=no_browser,
                        as_json=as_json,
                        say=say,
                    )
                except SetupError as error:
                    fail(_failed_code(error.reason), error.reason, error.format_message(), error.next or _again(wanted))
                return
            say()
            try:
                issuer = _require_cli_app(client, base)
                from otari_agent.setup import _record_pending  # noqa: PLC0415 - only an approval writes a link

                # Only the background child records a pending approval: a foreground raise leaves no link behind.
                record_link = _record_pending("limit", base, _figure(wanted)) if waiter else None
                issued: dict[str, Any] = {}
                new_key, _scopes, manage_url = _approve(
                    client,
                    base,
                    issuer=issuer,
                    limit=_figure(wanted),
                    expiration=expiration,
                    open_browser=not no_browser,
                    say=say,
                    issued=issued,
                    record_link=record_link,
                )
            except SetupError as error:
                code, reason, lead = _approval_outcome(error)
                fail(code, reason, lead, _again(wanted))
                return
            store.save(new_key)
            update_manifest(
                expires_at=_expiry_for(expiration, issued), **({"manage_url": manage_url} if manage_url else {})
            )
            claude_router_key(new_key)
            revoked = _revoke(client, base, key)
            # The raise is done by now: a balance that cannot be read must not turn it into a failure.
            try:
                after: KeyCheck | None = _read_cap(client, base, new_key)
            except _Unreachable:
                after = None
            applied = after.cap if after is not None else None
            say(f"Approved. The new key ending in {new_key[-4:]} is stored in {store.where}.")
            say("  The key it replaced was revoked." if revoked else "  Revoke the old key in the dashboard.")
            say(
                f"  The new key starts with the full {_usd(float(wanted))}: what the old one spent does not carry over."
            )
            outcome = _result("raised", applied, current)
            outcome.update({"old_key_revoked": revoked, "manage_url": manage_url or None})
            if after is None:
                outcome.update({"limit_usd": float(wanted), "balance_known": False})
                finish(0, outcome, f"Limit is now {_usd(float(wanted))}. The current balance could not be read.")
            elif applied is None:
                finish(0, outcome, "The new key has no spending limit.")
            else:
                finish(0, outcome, f"Limit is now {_usd(float(applied.limit))}. {applied.line}.")
    except _Unreachable as error:
        fail(EXIT_UNREACHABLE, "unreachable", error.format_message(), NEXT_STATUS)
    except SetupError as error:
        # A refused PUT or a Keychain that would not store the new key: still one object on stdout.
        again = error.next or (_again(wanted) if wanted is not None else NEXT_SETUP)
        fail(_failed_code(error.reason), error.reason, error.format_message(), again)
    except httpx.HTTPError:
        fail(EXIT_UNREACHABLE, "unreachable", _Unreachable(base).format_message(), NEXT_STATUS)


# The actions that change the limit, as opposed to showing it.
_CHANGES = frozenset({"set", "lowered", "raised"})


def _approval_outcome(error: SetupError) -> tuple[int, str, str]:
    """The exit code, reason and message for an approval that ended without a key."""
    if error.reason == "denied":
        return EXIT_DENIED, "denied", error.format_message()
    if error.reason == "timeout":
        return EXIT_TIMEOUT, "timeout", "Approval timed out. Nothing was created."
    return EXIT_REFUSED, error.reason, error.format_message()


def _failed_code(reason: str) -> int:
    """The exit code for a background raise that ended badly, by the reason it recorded."""
    codes = {
        "denied": EXIT_DENIED,
        "timeout": EXIT_TIMEOUT,
        "unreachable": EXIT_UNREACHABLE,
        "refused": EXIT_REFUSED,
        "limit_shared": EXIT_REFUSED,
    }
    return codes.get(reason, EXIT_FAILED)


def _again(amount: Decimal) -> str:
    """The exact command that tries the change again."""
    return f"otari limit {_figure(amount)}"


def _start_raise_waiter(*, base: str, amount: str, expiration: str, no_browser: bool, as_json: bool, say: Any) -> None:
    """Hand the approval to a background `limit --wait`, print its link, and return before it can block."""
    from otari_agent.setup import _claim_waiter, _expiration_given  # noqa: PLC0415 - only a detached raise needs these

    argv = [sys.executable, "-m", "otari_agent.cli", "limit", amount, "--wait", "--url", base]
    if _expiration_given():
        argv += ["--expiration", expiration]
    if no_browser:
        argv.append("--no-browser")
    if as_json:
        argv.append("--json")
    _claim_waiter(
        op="limit",
        base=base,
        amount=amount,
        argv=argv,
        say=say,
        as_json=as_json,
        note=_pending_note(),
        subject="The raise",
    )


def _lower(client: httpx.Client, base: str, key: str, wanted: Decimal) -> tuple[bool, Cap | None]:
    """Ask the gateway to lower or set the key's own limit.

    Returns whether the change was applied, and the cap the gateway then lists, which is None when it enforces none.
    """
    try:
        response = client.put(
            f"{base}{API_ROOT}/key/budget/limit", json={"limit_usd": float(wanted)}, headers=_auth(key)
        )
    except httpx.HTTPError:
        raise _Unreachable(base) from None
    if response.status_code in _NO_ROUTE:
        return False, None
    if response.status_code == httpx.codes.CONFLICT and _error_code(response) == SHARED_CODE:
        raise SetupError(_error_detail(response) or SHARED_MESSAGE, reason="limit_shared", next=NEXT_STATUS)
    if response.status_code != httpx.codes.OK:
        raise SetupError(f"Otari did not change the limit (HTTP {response.status_code}). Nothing was changed.")
    return True, _own_cap(response.json())


def _error_body(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _error_code(response: httpx.Response) -> str | None:
    code = _error_body(response).get("code")
    return code if isinstance(code, str) else None


def _error_detail(response: httpx.Response) -> str | None:
    detail = _error_body(response).get("detail")
    return detail if isinstance(detail, str) and detail else None


def _failure(reason: str, lead: str, next_command: str) -> dict[str, Any]:
    """The one object a failure prints; its message ends with the command that resolves it."""
    message = lead if lead.rstrip(".").endswith(next_command) else f"{lead} Run: {next_command}"
    return {"ok": False, "reason": reason, "message": message, "next": next_command}


def _result(action: str, now: Cap | None, before: Cap | None) -> dict[str, Any]:
    return {
        "ok": True,
        "status": "ok",
        "action": action,
        "limit_usd": None if now is None else float(now.limit),
        "remaining_usd": None if now is None else float(now.remaining),
        "previous_limit_usd": None if before is None else float(before.limit),
    }
