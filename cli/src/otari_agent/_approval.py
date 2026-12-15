"""Browser PKCE approval flow, callback server, key revocation, and background waiter coordination."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click
import httpx

from otari_agent import ui
from otari_agent._common import (
    API_ROOT,
    CLIENT_ID,
    CURSOR_HIDE,
    CURSOR_SHOW,
    NEXT_SETUP,
    NEXT_STATUS,
    O_NOFOLLOW,
    SetupError,
    create_private,
    flock_nb,
    flock_wait,
    funlock,
    lock_path,
    log_path,
    pending_path,
    read_state,
    result_path,
    state_dir,
    write_private,
)

if TYPE_CHECKING:
    import http.server

APPROVAL_TIMEOUT_SEC = 900
# How often the wait says how long is left.
WAIT_TICK_SEC = 30
# How long the command that started a background setup waits for it to publish the approval link.
WAITER_LINK_TIMEOUT_SEC = 15
# How much of a failed background run's log the command that started it shows.
WAITER_LOG_LINES = 20

_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_FRAME_SEC = 0.08
_ERASE_LINE = "\r\x1b[2K"

# The waiter's lock fds, so a command that ends in this process can let go of one.
_WAITER_LOCKS: list[int] = []


@dataclass
class Approval:
    """What the browser sent back to the loopback callback."""

    params: dict[str, str] = field(default_factory=dict)
    done: threading.Event = field(default_factory=threading.Event)
    page: str = ""
    # Where `/approve` sends the browser: the short link printed in the terminal stands for this address.
    authorize_url: str = ""


_CALLBACK_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Otari CLI</title>{refresh}
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {{ color-scheme: light dark; }}
  body {{ margin: 0; min-height: 100vh; display: grid; place-items: center;
    font: 16px/1.5 ui-sans-serif, system-ui, sans-serif; background: Canvas; color: CanvasText; }}
  main {{ max-width: 26rem; padding: 2rem; text-align: center; }}
  h1 {{ font-size: 1.25rem; margin: 0 0 .5rem; }}
  p {{ margin: 0; opacity: .7; }}
  a {{ color: inherit; }}
</style></head>
<body><main><h1>{title}</h1><p>{detail}</p></main></body></html>
"""


def _callback_page(title: str, detail: str, *, onward: str | None = None) -> str:
    refresh = f'<meta http-equiv="refresh" content="2;url={onward}">' if onward else ""
    return _CALLBACK_PAGE.format(title=title, detail=detail, refresh=refresh)


def serve_callback(approval: Approval, onward: str, *, choosing: bool = False) -> tuple[http.server.HTTPServer, str]:
    import http.server  # noqa: PLC0415 - only an approval needs a server; every other command skips the import

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/approve" and approval.authorize_url:
                self.send_response(302)
                self.send_header("Location", approval.authorize_url)
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            if parsed.path != "/callback":
                self.send_error(404)
                return
            approval.params = {name: values[0] for name, values in urllib.parse.parse_qs(parsed.query).items()}
            if "code" in approval.params:
                page = _callback_page(
                    "Otari CLI is connected",
                    "Go back to your terminal to choose which tools use Otari."
                    if choosing
                    else "Go back to your terminal. This tab returns to Otari in a moment.",
                    onward=onward,
                )
            else:
                page = _callback_page("Nothing was connected", "You can close this tab and run otari setup again.")
            body = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            approval.done.set()

        def log_message(self, *_: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/callback"


def origin(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _same_origin(first: str, second: str) -> bool:
    """Whether two addresses name one origin, compared the way a browser serializes one."""

    def normal(url: str) -> tuple[str, str, int | None] | None:
        parsed = urllib.parse.urlsplit(url.strip())
        scheme = parsed.scheme.lower()
        try:
            port = parsed.port
        except ValueError:
            return None
        if not (scheme and parsed.hostname):
            return None
        return scheme, parsed.hostname.lower(), None if port == {"http": 80, "https": 443}.get(scheme) else port

    return (found := normal(first)) is not None and found == normal(second)


def clock(seconds: float) -> str:
    whole = max(0, int(seconds + 0.999))
    return f"{whole // 60}m {whole % 60:02d}s"


def tty() -> bool:
    return sys.stdout.isatty()


def polished(as_json: bool) -> bool:
    """Whether output is for a person at a terminal: the shorter, redrawn form. JSON and pipes keep full detail."""
    return not as_json and tty()


def can_redraw() -> bool:
    return os.environ.get("TERM") != "dumb"


def terminal_width() -> int:
    return max(shutil.get_terminal_size().columns, 40)


def wrapped(text: str, *, indent: int, style: Callable[[str], str] = lambda line: line) -> str:
    """`text` wrapped at word boundaries to the terminal, every line indented and styled."""
    pad = " " * indent
    lines = textwrap.wrap(
        text, width=terminal_width(), initial_indent=pad, subsequent_indent=pad, break_long_words=False
    )
    return "\n".join(style(line) for line in lines)


def _countdown(seconds: float) -> str:
    whole = max(0, int(seconds + 0.999))
    return f"{whole // 60}:{whole % 60:02d}"


def wait_in_place(approval: Approval, deadline: float) -> None:
    """Wait on one line redrawn in place; the line is gone when this returns or raises."""
    out = sys.stdout
    out.write(CURSOR_HIDE)
    frame = 0
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise SetupError(
                    f"Approval timed out after {clock(APPROVAL_TIMEOUT_SEC)}. Nothing was created.",
                    reason="timeout",
                )
            spinner = ui.accent(_SPINNER[frame % len(_SPINNER)])
            out.write(f"{_ERASE_LINE}{spinner} {ui.dim(f'Waiting for your approval · {_countdown(left)} left')}")
            out.flush()
            if approval.done.wait(min(_FRAME_SEC, left)):
                return
            frame += 1
    finally:
        out.write(_ERASE_LINE + CURSOR_SHOW)
        out.flush()


def approve_key(
    client: httpx.Client,
    url: str,
    *,
    limit: str | None,
    expiration: str,
    open_browser: bool,
    say: Any,
    issued: dict[str, Any] | None = None,
    record_link: Any = None,
    choosing: bool = False,
    polished: bool = False,
    issuer: str | None,
) -> tuple[str, list[str], str]:
    """Run the browser approval and return the key, its scopes and the page that manages it.

    `issued`, when given, receives the token response's `expires_in` (seconds) if the gateway sends one.
    `record_link`, when given, is called with the approval link and its expiry before the wait starts.
    `choosing` says a tool checklist follows in the terminal, which the callback page tells the person.
    `polished` prints the short local link and one live waiting line instead of the full link and a line per 30s.
    `issuer` is the server the approval must come from, as `require_cli_app` reports it; None means `url`.
    """
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(24)
    approval = Approval()
    server, redirect_uri = serve_callback(approval, onward=origin(issuer or url) + "/", choosing=choosing)
    try:
        query = urllib.parse.urlencode(
            {
                "client_id": CLIENT_ID,
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                **({"limit": limit} if limit else {}),
                "expiration": expiration,
            }
        )
        link = f"{url}{API_ROOT}/oauth/apps/authorize?{query}"
        approval.authorize_url = link
        if record_link is not None:
            expiry = datetime.now(UTC) + timedelta(seconds=APPROVAL_TIMEOUT_SEC)
            record_link(link, expiry.isoformat(timespec="seconds"))
        say(ui.heading("Approve the key in your browser"))
        if polished:
            short = redirect_uri.removesuffix("/callback") + "/approve"
            lead = "Opened your browser. If it didn't open: " if open_browser else "Open this link to approve: "
            say(f"  {ui.dim(lead)}{ui.link(short)}")
        else:
            say(f"  {ui.link(link)}")
        say("")
        if open_browser:
            with contextlib.suppress(Exception):
                import webbrowser  # noqa: PLC0415 - only an approval opens a browser

                webbrowser.open(link)
        deadline = time.monotonic() + APPROVAL_TIMEOUT_SEC
        if polished and can_redraw():
            wait_in_place(approval, deadline)
        else:
            say(ui.dim(f"Waiting for your approval. {clock(APPROVAL_TIMEOUT_SEC)} left."))
            while not approval.done.wait(max(0.0, min(WAIT_TICK_SEC, deadline - time.monotonic()))):
                left = deadline - time.monotonic()
                if left <= 0:
                    raise SetupError(
                        f"Approval timed out after {clock(APPROVAL_TIMEOUT_SEC)}. Nothing was created.",
                        reason="timeout",
                    )
                say(ui.dim(f"  Still waiting for your approval. {clock(left)} left."))
    finally:
        # Let the page finish sending before the listener goes away.
        time.sleep(0.2)
        server.shutdown()
        server.server_close()

    if record_link is not None and not still_the_waiter():
        # A newer command stopped this one or took its place; the code must not become a key.
        raise SetupError("This approval was replaced by a later command. Nothing was stored.", reason="failed")
    params = approval.params
    if params.get("state") != state:
        raise SetupError("The approval did not come from this setup run. Nothing was stored.", reason="refused")
    if "error" in params:
        if params["error"] == "access_denied":
            raise SetupError("Approval denied in the browser. Nothing was created.", reason="denied")
        raise SetupError(f"Otari refused the approval: {params['error']}.", reason="refused")
    expected = issuer or url
    if not _same_origin(params.get("iss", ""), expected):
        sender = params.get("iss") or "an unnamed server"
        raise SetupError(
            f"The approval came from {sender}, not {origin(expected)}. Nothing was stored.", reason="refused"
        )
    response = client.post(
        f"{url}{API_ROOT}/oauth/apps/token",
        data={
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "redirect_uri": redirect_uri,
            "code": params["code"],
            "code_verifier": verifier,
        },
    )
    if response.status_code != httpx.codes.OK:
        raise SetupError("Otari did not issue the key. Nothing was stored.")
    body = response.json()
    if issued is not None and body.get("expires_in"):
        issued["expires_in"] = int(body["expires_in"])
    return body["access_token"], str(body.get("scope", "")).split(), str(body.get("manage_url", ""))


def require_cli_app(client: httpx.Client, url: str) -> str:
    """Stop before the browser opens when this gateway has not registered the CLI as an app.

    Returns the issuer its approvals name, which can differ from `url`: otari.ai's US API is
    api.otari.ai, while its approvals come from otari.ai.
    """
    response = client.get(
        f"{url}{API_ROOT}/oauth/apps/clients",
        params={"client_id": CLIENT_ID, "redirect_uri": "http://127.0.0.1/callback"},
    )
    if response.status_code != httpx.codes.OK:
        raise SetupError(
            f"{url} does not accept `otari setup` yet. Its operator registers the CLI as the "
            f'`{CLIENT_ID}` app first: see "Connect an app with OAuth" in the Otari docs.'
        )
    try:
        issuer = response.json().get("issuer")
    except (ValueError, AttributeError):
        return url
    if not isinstance(issuer, str):
        return url
    named = urllib.parse.urlsplit(issuer)
    # An http issuer only for an http gateway, which a local or test one is.
    allowed = {"https", "http"} if urllib.parse.urlsplit(url).scheme == "http" else {"https"}
    return issuer if named.scheme in allowed and named.hostname else url


def revoke_key(client: httpx.Client, base: str, key: str) -> bool:
    """Revoke a key, and say whether Otari answered success. It does for a key it already forgot."""
    try:
        return client.post(f"{base}{API_ROOT}/oauth/apps/revoke", data={"token": key}).is_success
    except httpx.HTTPError:
        return False


def revoke_into(answers: list[bool], base: str, key: str) -> None:
    """Run `revoke_key` on its own client, for a thread, and append what it answered."""
    with httpx.Client(timeout=30) as client:
        answers.append(revoke_key(client, base, key))


def expiration_given() -> bool:
    """Whether the caller named a lifetime, which makes a stored key with another one ask for a new key."""
    source = click.get_current_context().get_parameter_source("expiration")
    return source not in (None, click.core.ParameterSource.DEFAULT)


def detaches(*, wait: bool, no_wait: bool) -> bool:
    """Whether to leave the approval to a background process: nobody sees this output, or --no-wait asked."""
    return not wait and (no_wait or not sys.stdout.isatty())


def waiter_lock_path() -> Path:
    return state_dir() / "waiter.lock"


def release_waiter_lock() -> None:
    """Release the waiter's liveness lock, for a command that has finished."""
    while _WAITER_LOCKS:
        with contextlib.suppress(OSError):
            os.close(_WAITER_LOCKS.pop())


def waiter_lock() -> int:
    """Take the liveness lock a waiter holds until it exits; the returned fd must stay open.

    Liveness is the lock, not the pid: a sandbox can refuse to read another process's command line,
    and a pid alone cannot tell a live waiter from a number a new process reused.
    """
    state_dir().mkdir(parents=True, exist_ok=True)
    descriptor = os.open(waiter_lock_path(), os.O_WRONLY | os.O_CREAT, 0o600)
    assert os.get_inheritable(descriptor) is False  # noqa: S101
    deadline = time.monotonic() + 1.0
    while True:
        try:
            flock_nb(descriptor)
        except BlockingIOError:
            # A parent checking for a waiter holds the lock for a moment.
            if time.monotonic() > deadline:
                raise
            time.sleep(0.02)
            continue
        _WAITER_LOCKS.append(descriptor)
        return descriptor


def waiter_locked() -> bool:
    """Whether a waiter holds the lock right now: it is alive exactly while its lock is held."""
    try:
        descriptor = os.open(waiter_lock_path(), os.O_RDONLY | O_NOFOLLOW)
    except OSError:
        return False
    try:
        flock_nb(descriptor)
    except BlockingIOError:
        return True
    finally:
        funlock(descriptor)
        os.close(descriptor)
    return False


def lock_held_within(seconds: float) -> bool:
    """Whether a freshly spawned waiter has taken its lock yet."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if waiter_locked():
            return True
        time.sleep(0.02)
    return waiter_locked()


def stop_waiter() -> bool:
    """Stop the approval a recorded waiter is waiting on; True when a live waiter was signalled.

    The lock is what says the waiter is alive: while it is held the recorded pid cannot have been reused.
    A free lock means the record is stale, so nothing is signalled and the state is cleared.
    """
    record = read_state(pending_path())
    pid = (record or {}).get("pid")
    if not waiter_locked():
        with contextlib.suppress(FileNotFoundError):
            pending_path().unlink()
        return False
    if isinstance(pid, int) and pid > 0:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 2.0
        while waiter_locked() and time.monotonic() < deadline:
            time.sleep(0.05)
        if waiter_locked():
            with contextlib.suppress(OSError):
                os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            deadline = time.monotonic() + 1.0
            while waiter_locked() and time.monotonic() < deadline:
                time.sleep(0.05)
    with contextlib.suppress(FileNotFoundError):
        pending_path().unlink()
    return True


def pending_approval(
    *,
    op: str | None = None,
    base: str | None = None,
    amount: str | None = None,
    published: bool = True,
) -> dict[str, Any] | None:
    """The approval a live waiter is waiting on, when it is the one the caller means.

    `published` False also returns a record whose waiter has not written its link yet.
    """
    pending = read_state(pending_path())
    if pending is None:
        return None
    try:
        expires = datetime.fromisoformat(str(pending.get("expires_at")))
    except ValueError:
        return None
    if expires <= datetime.now(UTC) or not waiter_locked():
        return None
    if op is not None and pending.get("op") != op:
        return None
    if base is not None and str(pending.get("base") or "") != base:
        return None
    if amount is not None and str(pending.get("amount") or "") != amount:
        return None
    if published and not pending.get("url"):
        return None
    return pending


def last_setup() -> dict[str, Any] | None:
    return read_state(result_path())


def waiter_record(op: str, base: str, amount: str | None, pid: int) -> dict[str, Any]:
    """What a pending approval is for, and the process waiting on it."""
    record: dict[str, Any] = {
        "op": op,
        "base": base,
        "url": "",
        "expires_at": (datetime.now(UTC) + timedelta(seconds=APPROVAL_TIMEOUT_SEC)).isoformat(timespec="seconds"),
        "pid": pid,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if amount is not None:
        record["amount"] = amount
    return record


def record_pending(op: str, base: str, amount: str | None = None) -> Any:
    """The recorder a waiter hands `approve_key`, so its link says which command and address it is for."""

    def record(link: str, expires_at: str) -> None:
        document = waiter_record(op, base, amount, os.getpid())
        document["url"] = link
        document["expires_at"] = expires_at
        write_private(pending_path(), json.dumps(document, indent=2) + "\n")

    return record


def still_the_waiter() -> bool:
    """Whether this process is the one the pending record names; a newer command may have replaced it."""
    record = read_state(pending_path())
    return record is not None and record.get("pid") == os.getpid()


def record_result(*, ok: bool, reason: str | None, message: str, next: str | None = None, op: str = "setup") -> None:
    """Record how a setup or a limit change ended and the command that follows it, for `otari status`."""
    document = {
        "op": op,
        "ok": ok,
        "reason": reason,
        "message": message,
        "next": next or (NEXT_STATUS if ok else NEXT_SETUP),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    write_private(result_path(), json.dumps(document, indent=2) + "\n")


def clear_own_pending() -> None:
    """Remove the pending record only when it is this process's own; another command's link is not ours."""
    record = read_state(pending_path())
    if record is not None and record.get("pid") == os.getpid():
        with contextlib.suppress(FileNotFoundError):
            pending_path().unlink()


def clear_dead_pending() -> None:
    """Remove a pending record no live waiter is behind, so a finished run leaves no link on disk."""
    if read_state(pending_path()) is None or waiter_locked():
        return
    with contextlib.suppress(FileNotFoundError):
        pending_path().unlink()


def finish_waiter(*, ok: bool, reason: str | None, message: str, next: str | None = None, op: str = "setup") -> None:
    """Record how a background run ended, and clear the link it was waiting on."""
    record_result(ok=ok, reason=reason, message=message, next=next, op=op)
    clear_own_pending()


def state_lock() -> Any:
    """An exclusive lock over the pending record and the spawn, so two commands cannot both start a waiter."""
    state_dir().mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock_path(), os.O_WRONLY | os.O_CREAT, 0o600)
    handle = os.fdopen(descriptor, "w", encoding="utf-8")
    flock_wait(handle.fileno())
    return handle


def say_for(as_json: bool) -> Any:
    def say(text: str = "") -> None:
        # Progress goes to stderr in JSON mode, so stdout stays one object. Flushed
        # at once: an agent's shell call shows nothing else while it waits.
        click.echo(text, err=as_json)
        (sys.stderr if as_json else sys.stdout).flush()

    return say


def show_pending(pending: dict[str, Any], *, say: Any, as_json: bool, note: str | None = None) -> None:
    """Print the approval link and what to do next; `note` replaces the setup-specific paragraph."""
    link = str(pending["url"])
    say(ui.heading("Approve the key in your browser"))
    say(f"  {ui.link(link)}")
    say("")
    say(
        note
        if note is not None
        else (
            "Approve this in the browser. Setup finishes in the background; run "
            f"{ui.command('otari status')} to see when it is done "
            f"(the link works for {APPROVAL_TIMEOUT_SEC // 60} minutes)."
        )
    )
    if as_json:
        click.echo(
            json.dumps(
                {
                    "ok": True,
                    "status": "pending",
                    "approval_url": link,
                    "expires_at": pending.get("expires_at"),
                    "next": "otari status",
                }
            )
        )


def say_log_tail(say: Any) -> None:
    try:
        text = log_path().read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return
    lines = text.splitlines()[-WAITER_LOG_LINES:]
    if lines:
        say(ui.dim("\n".join(lines)))


def spawn_waiter(argv: list[str], log: Path) -> subprocess.Popen[bytes]:
    """Start a waiter with no terminal and a session of its own, its output in the log."""
    log.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    detach: dict[str, Any] = {"start_new_session": True}
    if sys.platform == "win32":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        detach = {"creationflags": flags}
    with os.fdopen(descriptor, "wb") as handle:
        return subprocess.Popen(  # noqa: S603
            argv,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            **detach,
        )


def busy_error() -> SetupError:
    """For a waiting run that finds another one alive: one approval waits at a time."""
    return SetupError("Another otari approval is already waiting in the background.", next=NEXT_STATUS)


def other_approval_error(pending: dict[str, Any]) -> SetupError:
    """Refuse to replace another command's approval, naming its link so the person can finish it now."""
    command = "otari setup" if pending.get("op") == "setup" else f"otari limit {pending.get('amount') or ''}".rstrip()
    link = str(pending.get("url") or "")
    if link:
        lead = f"An approval for {command} is already pending. Approve it in the browser, then run this again: {link}"
        return SetupError(lead, reason="other_approval_pending", next=link)
    lead = f"An approval for {command} is already starting. Run {NEXT_STATUS} for its link, then run this again."
    return SetupError(lead, reason="other_approval_pending", next=NEXT_STATUS)


def claim_waiter(
    *,
    op: str,
    base: str,
    amount: str | None,
    argv: list[str],
    say: Any,
    as_json: bool,
    note: str | None,
    subject: str,
) -> None:
    """Reuse the pending approval this command asks for, or stop the one it replaces and start its own.

    The check, the stop, the unlink and the spawn all happen under one lock, so two commands starting at
    the same moment cannot both leave a waiter behind.
    """
    child: subprocess.Popen[bytes] | None = None
    with state_lock():
        other = pending_approval(published=False)
        if other is not None and other.get("op") != op:
            raise other_approval_error(other)
        if pending_approval(op=op, base=base, amount=amount, published=False) is None:
            stop_waiter()
            # A link or a result from an earlier run would otherwise be read as this one's.
            for path in (pending_path(), result_path()):
                with contextlib.suppress(FileNotFoundError):
                    path.unlink()
            child = spawn_waiter(argv, log_path())
            taken = child.poll() is None and lock_held_within(2.0)
            if taken:
                # Claim the slot before the lock goes, so a command starting now sees a waiter, not an empty file.
                # Only into an empty slot: the waiter may already have published its link there.
                record = waiter_record(op, base, amount, child.pid)
                create_private(pending_path(), json.dumps(record, indent=2) + "\n")
    await_waiter(op=op, base=base, amount=amount, child=child, say=say, as_json=as_json, note=note, subject=subject)


def await_waiter(
    *,
    op: str,
    base: str,
    amount: str | None,
    child: subprocess.Popen[bytes] | None,
    say: Any,
    as_json: bool,
    note: str | None,
    subject: str,
) -> None:
    """Wait for the matching waiter to publish its link, then print it, or report how it ended."""
    deadline = time.monotonic() + WAITER_LINK_TIMEOUT_SEC
    while time.monotonic() < deadline:
        if (pending := pending_approval(op=op, base=base, amount=amount)) is not None:
            show_pending(pending, say=say, as_json=as_json, note=note)
            raise click.exceptions.Exit(0)
        if child is not None:
            if child.poll() is not None:
                break
        elif pending_approval(op=op, base=base, amount=amount, published=False) is None:
            break
        time.sleep(0.1)
    log = log_path()
    last = last_setup()
    clear_dead_pending()
    say_log_tail(say)
    if last is not None and last.get("ok"):
        say(str(last.get("message") or "It finished."))
        if as_json:
            click.echo(json.dumps({"ok": True, "status": "ok", "next": NEXT_STATUS}))
        raise click.exceptions.Exit(0)
    if last is not None:
        raise SetupError(
            str(last.get("message") or f"{subject} failed."),
            reason=str(last.get("reason") or "failed"),
            next=str(last["next"]) if last.get("next") else None,
        )
    if child is not None:
        running = child.poll() is None
    else:
        running = pending_approval(op=op, base=base, amount=amount, published=False) is not None
    if running:
        say(f"{subject} is still starting in the background; run {ui.command(NEXT_STATUS)} to see when it is done.")
        say(ui.dim(f"  Its log is {log}."))
        if as_json:
            click.echo(json.dumps({"ok": True, "status": "starting", "next": NEXT_STATUS}))
        raise click.exceptions.Exit(0)
    raise SetupError(f"{subject} failed before it could ask for approval. Its log is {log}.", reason="failed")
