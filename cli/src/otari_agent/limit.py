"""`otari limit`: read or change the spending limit of the key this machine's tools use.

Lowering a limit, or setting one where there is none, is something the key may do for itself, so it
takes effect at once. Raising it is not: a key that could raise its own limit would not be limited, so
that goes through the same browser approval `otari setup` uses and ends with a new key in the Keychain.
"""

from __future__ import annotations

import contextlib
import json
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import click
import httpx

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

EXIT_NOT_SET_UP = 1
EXIT_REFUSED = 2
NEEDS_APPROVAL_CODE = "key_limit_needs_approval"
# A key from before the limit route, or one without the usage:read scope, is told to ask in the browser instead.
_NO_ROUTE = (httpx.codes.FORBIDDEN, httpx.codes.NOT_FOUND, httpx.codes.METHOD_NOT_ALLOWED)
_EPSILON = Decimal("0.0000005")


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

    Only a 401 means the key is dead: a key without the usage:read scope, or a gateway from before the route,
    still works but cannot say what its cap is.
    """
    try:
        response = client.get(f"{base}{API_ROOT}/key/budget", headers=_auth(key))
    except httpx.HTTPError:
        raise SetupError(f"Could not reach Otari at {base}. Check the address and your connection.") from None
    if response.status_code == httpx.codes.OK:
        return KeyCheck(works=True, readable=True, cap=_own_cap(response.json()))
    return KeyCheck(works=response.status_code in _NO_ROUTE)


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
@click.option("--json", "as_json", is_flag=True, help="Print one JSON object when done. It never contains the key.")
def limit(usd: str | None, url: str | None, no_browser: bool, expiration: str, as_json: bool) -> None:
    """Show the spending limit on this machine's Otari key, or change it.

    With no amount, prints the limit and what is left. Lowering the limit, or setting one where there is
    none, applies at once. Raising it needs your approval in the browser and replaces the key.

    Exit codes: 0 done, 1 not set up, 2 refused.
    """
    wanted = None if usd is None else _amount(usd)

    def say(text: str = "") -> None:
        # Progress goes to stderr in JSON mode, so stdout stays one object.
        click.echo(text, err=as_json)
        (sys.stderr if as_json else sys.stdout).flush()

    def finish(code: int, result: dict[str, Any], message: str | None = None) -> None:
        if as_json:
            click.echo(json.dumps(result))
        elif message:
            click.echo(message, err=code != 0)
        if code:
            raise click.exceptions.Exit(code)

    try:
        base = _resolve_url(url)
    except SetupError:
        finish(
            EXIT_NOT_SET_UP,
            {"status": "not_set_up", "error": "Not set up. Run `otari setup` first."},
            "Not set up. Run `otari setup` first.",
        )
        return
    store = KeyStore(base)
    key = store.load()
    with httpx.Client(timeout=30, follow_redirects=False) as client:
        check = _read_cap(client, base, key) if key else KeyCheck(works=False)
        if key is None or not check.works:
            reason = "No key is stored for" if key is None else "The stored key no longer works at"
            message = f"{reason} {base}. Run `otari setup` first."
            finish(EXIT_NOT_SET_UP, {"status": "not_set_up", "url": base, "error": message}, message)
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
            assert current is not None  # noqa: S101
            say(f"Raising the limit from {_usd(float(current.limit))} to {_usd(float(wanted))} needs your approval.")
            say("A key cannot raise its own limit, so you approve a new key with the limit you want.")
        say()
        try:
            _require_cli_app(client, base)
            new_key, _scopes, manage_url = _approve(
                client, base, limit=_figure(wanted), expiration=expiration, open_browser=not no_browser, say=say
            )
        except SetupError as error:
            message = f"Not changed. {error.message}"
            finish(EXIT_REFUSED, {"status": "refused", "url": base, "error": message}, message)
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


def _lower(client: httpx.Client, base: str, key: str, wanted: Decimal) -> Cap | None:
    """Ask the gateway to lower or set the key's own limit; the new cap, or None when the key may not."""
    try:
        response = client.put(
            f"{base}{API_ROOT}/key/budget/limit", json={"limit_usd": float(wanted)}, headers=_auth(key)
        )
    except httpx.HTTPError:
        raise SetupError(f"Could not reach Otari at {base}. Check the address and your connection.") from None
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


def _result(action: str, now: Cap | None, before: Cap | None) -> dict[str, Any]:
    return {
        "status": "ok",
        "action": action,
        "limit_usd": None if now is None else float(now.limit),
        "remaining_usd": None if now is None else float(now.remaining),
        "previous_limit_usd": None if before is None else float(before.limit),
    }
