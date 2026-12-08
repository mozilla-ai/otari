"""`otari limit`: read or change the spending limit of the key this machine's tools use.

Lowering a limit, or setting one where there is none, is something the key may do for itself, so it
takes effect at once. Raising it is not: a key that could raise its own limit would not be limited, so
that goes through the same browser approval `otari setup` uses and ends with a new key in the Keychain.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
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
    _require_cli_app,
    _resolve_url,
    _usd,
    claude_router_key,
)

# Replaced in tests: the background `limit --wait` a detached raise starts.
_Popen = subprocess.Popen

EXIT_FAILED = 1
EXIT_DENIED = 3
EXIT_TIMEOUT = 4
EXIT_UNREACHABLE = 5
EXIT_REFUSED = 8
# What a failure says to run next: the command that resolves it.
NEXT_SETUP = "otari setup"
NEXT_STATUS = "otari status"
NEEDS_APPROVAL_CODE = "key_limit_needs_approval"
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

    def __init__(self, base: str) -> None:
        super().__init__(
            f"Could not reach Otari at {base}. Check the address and your connection.", reason="unreachable"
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

    A 403 is a key without the usage:read scope: it works but cannot say what its cap is.
    """
    try:
        response = client.get(f"{base}{API_ROOT}/key/budget", headers=_auth(key))
    except httpx.HTTPError:
        raise _Unreachable(base) from None
    if response.status_code == httpx.codes.OK:
        return KeyCheck(works=True, readable=True, cap=_own_cap(response.json()))
    return KeyCheck(works=response.status_code == httpx.codes.FORBIDDEN)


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

    def finish(code: int, result: dict[str, Any], message: str | None = None) -> None:
        if wait:
            from otari_agent.setup import _finish_waiter  # noqa: PLC0415 - only the background child records

            _finish_waiter(
                ok=code == 0,
                reason=None if code == 0 else str(result.get("reason") or "failed"),
                message=message or str(result.get("message") or "The limit was changed."),
            )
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
                applied = _lower(client, base, key, wanted)
                if applied is not None:
                    action = "set" if current is None else "lowered"
                    verb = "set to" if current is None else "lowered to"
                    finish(0, _result(action, applied, current), f"Limit {verb} {_usd(float(wanted))}. {applied.line}.")
                    return
                say("This key cannot change its own limit, so this needs your approval in the browser.")
            else:
                say(
                    "Raising the limit creates a new key with the new limit and revokes this one. "
                    "Approve it in the browser."
                )
                from otari_agent.setup import _detaches  # noqa: PLC0415 - only a raise can detach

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
                        fail(_failed_code(error.reason), error.reason, error.format_message(), _again(wanted))
                    return
            say()
            try:
                _require_cli_app(client, base)
                from otari_agent.setup import _record_pending  # noqa: PLC0415 - only an approval writes a link

                new_key, _scopes, manage_url = _approve(
                    client,
                    base,
                    limit=_figure(wanted),
                    expiration=expiration,
                    open_browser=not no_browser,
                    say=say,
                    record_link=_record_pending,
                )
            except SetupError as error:
                code, reason, lead = _approval_outcome(error)
                fail(code, reason, lead, _again(wanted))
                return
            store.save(new_key)
            claude_router_key(new_key)
            revoked = _revoke(client, base, key)
            applied = _read_cap(client, base, new_key).cap
            say(f"Approved. The new key ending in {new_key[-4:]} is stored in {store.where}.")
            say("  The key it replaced was revoked." if revoked else "  Revoke the old key in the dashboard.")
            outcome = _result("raised", applied, current)
            outcome.update({"old_key_revoked": revoked, "manage_url": manage_url or None})
            if applied is None:
                finish(0, outcome, "The new key has no spending limit.")
            else:
                finish(0, outcome, f"Limit is now {_usd(float(applied.limit))}. {applied.line}.")
    except _Unreachable as error:
        fail(EXIT_UNREACHABLE, "unreachable", error.format_message(), NEXT_STATUS)
    except httpx.HTTPError:
        fail(EXIT_UNREACHABLE, "unreachable", _Unreachable(base).format_message(), NEXT_STATUS)


def _approval_outcome(error: SetupError) -> tuple[int, str, str]:
    """The exit code, reason and message for an approval that ended without a key."""
    if error.reason == "denied":
        return EXIT_DENIED, "denied", error.format_message()
    if error.reason == "timeout":
        return EXIT_TIMEOUT, "timeout", "Approval timed out. Nothing was created."
    return EXIT_REFUSED, error.reason, error.format_message()


def _failed_code(reason: str) -> int:
    """The exit code for a background raise that ended badly, by the reason it recorded."""
    codes = {"denied": EXIT_DENIED, "timeout": EXIT_TIMEOUT, "unreachable": EXIT_UNREACHABLE, "refused": EXIT_REFUSED}
    return codes.get(reason, EXIT_FAILED)


def _again(amount: Decimal) -> str:
    """The exact command that tries the change again."""
    return f"otari limit {_figure(amount)}"


def _start_raise_waiter(*, base: str, amount: str, expiration: str, no_browser: bool, as_json: bool, say: Any) -> None:
    """Hand the approval to a background `limit --wait`, print its link, and return before it can block."""
    from otari_agent.setup import (  # noqa: PLC0415 - only a raise nobody is watching needs these
        WAITER_LINK_TIMEOUT_SEC,
        _expiration_given,
        _last_setup,
        _log_path,
        _pending,
        _pending_path,
        _result_path,
        _say_log_tail,
        _show_pending,
    )

    pending = _pending()
    if pending is not None:
        say()
        _show_pending(pending, say=say, as_json=as_json, note=_pending_note())
        raise click.exceptions.Exit(0)
    argv = [sys.executable, "-m", "otari_agent.cli", "limit", amount, "--wait", "--url", base]
    if _expiration_given():
        argv += ["--expiration", expiration]
    if no_browser:
        argv.append("--no-browser")
    if as_json:
        argv.append("--json")
    # A link or a result from an earlier run would otherwise be read as this one's.
    for path in (_pending_path(), _result_path()):
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
    log = _log_path()
    log.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        child = _Popen(  # noqa: S603
            argv,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + WAITER_LINK_TIMEOUT_SEC
    while time.monotonic() < deadline:
        if (pending := _pending()) is not None:
            say()
            _show_pending(pending, say=say, as_json=as_json, note=_pending_note())
            raise click.exceptions.Exit(0)
        if child.poll() is not None:
            break
        time.sleep(0.1)
    last = _last_setup()
    _say_log_tail(say)
    if last is not None and last.get("ok"):
        say(str(last.get("message") or "The limit was changed."))
        if as_json:
            click.echo(json.dumps({"ok": True, "status": "ok", "next": NEXT_STATUS}))
        raise click.exceptions.Exit(0)
    if last is not None:
        raise SetupError(f"The raise did not start. Its log is {log}.", reason=str(last.get("reason") or "failed"))
    say(f"The raise is starting in the background; run {ui.command(NEXT_STATUS)} to see when it is done.")
    say(ui.dim(f"  Its log is {log}."))
    if as_json:
        click.echo(json.dumps({"ok": True, "status": "starting", "next": NEXT_STATUS}))
    raise click.exceptions.Exit(0)


def _lower(client: httpx.Client, base: str, key: str, wanted: Decimal) -> Cap | None:
    """Ask the gateway to lower or set the key's own limit; the new cap, or None when the key may not."""
    try:
        response = client.put(
            f"{base}{API_ROOT}/key/budget/limit", json={"limit_usd": float(wanted)}, headers=_auth(key)
        )
    except httpx.HTTPError:
        raise _Unreachable(base) from None
    if response.status_code in _NO_ROUTE:
        return None
    if response.status_code != httpx.codes.OK:
        raise SetupError(f"Otari did not change the limit (HTTP {response.status_code}). Nothing was changed.")
    return _own_cap(response.json())


def _revoke(client: httpx.Client, base: str, key: str) -> bool:
    """Revoke the key the new one replaced; the gateway answers success for a key it already forgot."""
    with contextlib.suppress(httpx.HTTPError):
        response = client.post(f"{base}{API_ROOT}/oauth/apps/revoke", data={"token": key})
        return response.status_code == httpx.codes.OK
    return False


def _failure(reason: str, lead: str, next_command: str) -> dict[str, Any]:
    """The one object a failure prints; its message ends with the command that resolves it."""
    return {"ok": False, "reason": reason, "message": f"{lead} Run: {next_command}", "next": next_command}


def _result(action: str, now: Cap | None, before: Cap | None) -> dict[str, Any]:
    return {
        "ok": True,
        "status": "ok",
        "action": action,
        "limit_usd": None if now is None else float(now.limit),
        "remaining_usd": None if now is None else float(now.remaining),
        "previous_limit_usd": None if before is None else float(before.limit),
    }
