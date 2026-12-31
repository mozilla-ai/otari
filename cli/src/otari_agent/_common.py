from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn

import click

from otari_agent import ui

CLIENT_ID = "otari-cli"
KEYCHAIN_SERVICE = "Otari"
API_ROOT = "/api/v1"
HOSTED_URL = "https://api.otari.ai"
DEFAULT_EXPIRATION = "30-days"
EXPIRATIONS = ("1-hour", "1-day", "7-days", "30-days", "90-days", "180-days", "1-year", "never")
LIFETIMES = {
    "1-hour": timedelta(hours=1),
    "1-day": timedelta(days=1),
    "7-days": timedelta(days=7),
    "30-days": timedelta(days=30),
    "90-days": timedelta(days=90),
    "180-days": timedelta(days=180),
    "1-year": timedelta(days=365),
}
MIN_REQUEST_USD = 0.01

EXIT_FAILED = 1
EXIT_NOT_SET_UP = 1
EXIT_DENIED = 3
EXIT_TIMEOUT = 4
EXIT_UNREACHABLE = 5
EXIT_TEST_FAILED = 6
EXIT_LIMIT_REACHED = 7
EXIT_REFUSED = 8

NEXT_SETUP = "otari setup"
NEXT_STATUS = "otari status"
REASON_CODES = {
    "pending": EXIT_NOT_SET_UP,
    "no_funds": EXIT_LIMIT_REACHED,
    "denied": EXIT_DENIED,
    "timeout": EXIT_TIMEOUT,
    "unreachable": EXIT_UNREACHABLE,
    "test_failed": EXIT_TEST_FAILED,
    "limit_reached": EXIT_LIMIT_REACHED,
    "refused": EXIT_REFUSED,
    "other_approval_pending": EXIT_NOT_SET_UP,
}
REASON_NEXT = {"unreachable": NEXT_STATUS, "limit_reached": "otari limit <usd>"}

CURSOR_HIDE = "\x1b[?25l"
CURSOR_SHOW = "\x1b[?25h"

READ_KEY_SCRIPT = "import sys;sys.stdout.write(open(sys.argv[1],encoding='utf-8').read().strip())"
O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

RECEIPTS_ENV = "OTARI_HOOK_REPORT_TASK"
RECEIPTS_MANAGED = "setup"
# Every tool, not only the shell that can change the branch: the same hook tells the agent what its task
# has cost, and before a tool is where it can hold the agent back once when the task's budget is spent.
_RECEIPT_EVENTS: dict[str, str | None] = {
    "UserPromptSubmit": None,
    "PreToolUse": None,
    "PostToolUse": None,
    "PostToolUseFailure": None,
}
_RECEIPT_ARGV = ["hook", "--harness", "claude-code", "--task-only"]


class SetupError(click.ClickException):
    def __init__(self, message: str, reason: str = "failed", next: str | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.next = next

    def show(self, file: Any = None) -> None:
        click.echo(ui.failed(self.format_message()), err=True, file=file)


def exit_code(reason: str) -> int:
    return REASON_CODES.get(reason, EXIT_FAILED)


def failure_payload(reason: str, lead: str, next_command: str) -> dict[str, Any]:
    message = lead if lead.rstrip(".").endswith(next_command) else f"{lead} Run: {next_command}"
    return {"ok": False, "reason": reason, "message": message, "next": next_command}


def fail_with_error(as_json: bool, error: SetupError) -> NoReturn:
    next_command = error.next or REASON_NEXT.get(error.reason, NEXT_SETUP)
    failure = failure_payload(error.reason, error.format_message(), next_command)
    if as_json:
        click.echo(json.dumps(failure))
    else:
        click.echo(ui.failed(failure["message"]), err=True)
    raise click.exceptions.Exit(exit_code(error.reason))


def flock_nb(descriptor: int) -> None:
    if sys.platform == "win32":
        import msvcrt  # noqa: PLC0415

        # msvcrt locks from the current file position.
        os.lseek(descriptor, 0, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise BlockingIOError(str(error)) from error
        return
    import fcntl  # noqa: PLC0415

    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


def flock_wait(descriptor: int) -> None:
    while True:
        try:
            flock_nb(descriptor)
            return
        except BlockingIOError:
            time.sleep(0.05)


def funlock(descriptor: int) -> None:
    """Release a lock before closing: Windows can keep it held for a while after the close."""
    if sys.platform == "win32":
        import msvcrt  # noqa: PLC0415

        os.lseek(descriptor, 0, os.SEEK_SET)
        with contextlib.suppress(OSError):
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)


def home_dir() -> Path:
    return Path(os.environ.get("OTARI_SETUP_HOME") or Path.home())


def state_dir() -> Path:
    return home_dir() / ".config" / "otari"


def manifest_path() -> Path:
    return state_dir() / "setup.json"


def pending_path() -> Path:
    return state_dir() / "pending-approval.json"


def result_path() -> Path:
    return state_dir() / "last-setup.json"


def log_path() -> Path:
    return state_dir() / "setup.log"


def lock_path() -> Path:
    return state_dir() / "setup.lock"


def claude_settings_path() -> Path:
    return (Path(os.environ.get("CLAUDE_CONFIG_DIR") or home_dir() / ".claude") / "otari.json").absolute()


def codex_profile_path() -> Path:
    return Path(os.environ.get("CODEX_HOME") or home_dir() / ".codex") / "otari.config.toml"


def opencode_config_path() -> Path:
    return state_dir() / "opencode.json"


def create_private(path: Path, text: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        try:
            os.link(temporary, path)
        except FileExistsError:
            return False
        return True
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temporary)


def write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IRUSR | stat.S_IWUSR
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def read_state(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def tilde(path: Path) -> str:
    try:
        return str(Path("~", path.relative_to(Path.home())))
    except ValueError:
        return str(path)


def otari_binary_path() -> str:
    """A hook subprocess lacks the shell's PATH, so argv[0] is kept unresolved: resolving it would
    pin a Cellar path the next upgrade breaks.
    """
    if sys.argv and sys.argv[0]:
        invoked = Path(os.path.abspath(sys.argv[0]))
        if invoked.name == "otari" and invoked.is_file():
            return str(invoked)
    return str(Path(sys.executable).with_name("otari"))


@dataclass(frozen=True)
class KeyStore:
    url: str
    recovery: bool = False

    @property
    def _service(self) -> str:
        return f"{KEYCHAIN_SERVICE} recovery" if self.recovery else KEYCHAIN_SERVICE

    @property
    def uses_keychain(self) -> bool:
        return (
            sys.platform == "darwin"
            and shutil.which("security") is not None
            and not os.environ.get("OTARI_SETUP_NO_KEYCHAIN")
        )

    @property
    def _file(self) -> Path:
        host = urllib.parse.urlparse(self.url).netloc.replace(":", "_") or "otari"
        return state_dir() / "keys" / (f"{host}.previous" if self.recovery else f"{host}.key")

    @property
    def where(self) -> str:
        return f"your macOS Keychain ({KEYCHAIN_SERVICE})" if self.uses_keychain else tilde(self._file)

    def helper_argv(self) -> list[str]:
        if self.uses_keychain:
            return ["security", "find-generic-password", "-s", self._service, "-a", self.url, "-w"]
        if sys.platform == "win32":
            return [sys.executable, "-I", "-c", READ_KEY_SCRIPT, str(self._file)]
        return ["cat", str(self._file)]

    def helper(self) -> str:
        return shlex.join(self.helper_argv())

    def save(self, key: str) -> None:
        if self.uses_keychain:
            # Through stdin, not argv, so the key never shows in the process list.
            command = shlex.join(
                ["add-generic-password", "-U", "-s", self._service, "-a", self.url, "-l", "Otari API key", "-w", key]
            )
            done = subprocess.run(  # noqa: S603
                ["security", "-i"], input=command + "\n", text=True, capture_output=True, check=False
            )
            if done.returncode == 0:
                return
            raise SetupError("Could not store the key in your Keychain. Set OTARI_SETUP_NO_KEYCHAIN=1 to use a file.")
        write_private(self._file, key)

    def load(self) -> str | None:
        if self.uses_keychain:
            done = subprocess.run(self.helper_argv(), text=True, capture_output=True, check=False)  # noqa: S603
            if done.returncode == 44:  # errSecItemNotFound (-25300) as a process exit status
                return None
            if done.returncode or not done.stdout.strip():
                raise SetupError("Could not read the Otari key. Check access to your macOS Keychain and retry.")
            return done.stdout.strip()
        try:
            return self._file.read_text(encoding="utf-8").strip() or None
        except FileNotFoundError:
            return None

    def replace(self, previous: str | None, key: str, rollback: contextlib.ExitStack) -> None:
        """Switch keys under the state lock, with the manifest as the commit point."""
        if self.load() != previous:
            raise SetupError("The Otari key changed. Run the command again.")
        if previous == key:
            return

        def restore() -> None:
            if self.load() == key:
                if previous is None:
                    self.forget()
                else:
                    self.save(previous)

        manifest = read_manifest()
        if previous and manifest.get("url") == self.url:
            record = read_state(_recovery_path()) or {}
            record["switch"] = _switch_proof(self.url, previous, key, manifest)
            write_private(_recovery_path(), json.dumps(record))
            KeyStore(self.url, recovery=True).save(previous)
        rollback.callback(restore)
        self.save(key)

    def forget(self) -> None:
        if self.uses_keychain:
            done = subprocess.run(  # noqa: S603
                ["security", "delete-generic-password", "-s", self._service, "-a", self.url],
                capture_output=True,
                check=False,
            )
            if self.recovery and done.returncode not in (0, 44):
                raise SetupError(
                    "Could not clear the Otari recovery key. Check access to your macOS Keychain and retry."
                )
        with contextlib.suppress(FileNotFoundError):
            self._file.unlink()


def read_manifest() -> dict[str, Any]:
    try:
        loaded = json.loads(manifest_path().read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def snapshot_id(url: str, key: str, text: str) -> str:
    """Only reuse a complete snapshot written for this gateway and credential."""
    return hmac.digest(key.encode(), f"{url}\0{text}".encode(), "sha256").hex()


def _recovery_path() -> Path:
    return state_dir() / "profile-recovery.json"


def _switch_proof(url: str, previous: str, key: str, manifest: dict[str, Any]) -> str:
    # Bind both credentials to this exact pre-commit manifest without putting either key in the journal.
    prior = snapshot_id(url, previous, json.dumps(manifest, sort_keys=True))
    return snapshot_id(url, key, "switch\0" + prior)


def _clear_recovery() -> None:
    journal = _recovery_path()
    if journal.is_symlink() or not journal.is_file():
        return
    if (read_state(journal) or {}).get("switch") and (url := read_manifest().get("url")):
        KeyStore(url, recovery=True).forget()
    journal.unlink(missing_ok=True)


def _save_recovery(originals: dict[Path, str | None], changes: dict[Path, str]) -> None:
    """Retain only previously verified settings until the new manifest is committed."""
    manifest = read_manifest()
    url = manifest.get("url")
    if not url or not (key := KeyStore(url).load()):
        return
    snapshots = manifest.get("picker_snapshots", {})
    catalog = state_dir() / "codex-models.json"
    backup = {}
    for path, signature in (
        (claude_settings_path(), snapshots.get("claude-code")),
        (codex_profile_path(), snapshots.get("codex")),
        (opencode_config_path(), manifest.get("opencode_snapshot")),
    ):
        text = originals.get(path)
        if not signature or not text:
            continue
        files = {path: text}
        if path == codex_profile_path() and "model_catalog_json =" in text:
            models = originals.get(catalog)
            if catalog not in changes and not catalog.is_symlink() and catalog.is_file():
                models = catalog.read_text(encoding="utf-8", errors="replace")
            if not models:
                continue
            files[catalog] = models
        if signature != snapshot_id(url, key, "\0".join(files.values())):
            continue
        for file, old in files.items():
            if file in changes and old != changes[file]:
                backup[str(file)] = [old, hashlib.sha256(changes[file].encode()).hexdigest()]
    if backup:
        payload = json.dumps([manifest, backup], sort_keys=True)
        proof = snapshot_id(url, key, "recovery\0" + payload)
        write_private(_recovery_path(), json.dumps({"files": backup, "proof": proof}))


def recover_profiles() -> None:
    """Recover a killed writer under the state lock, leaving later commits and manual edits alone."""
    journal = _recovery_path()
    if journal.is_symlink() or not journal.is_file():
        return
    record = read_state(journal) or {}
    manifest = read_manifest()
    url = manifest.get("url")
    backup = record.get("files")
    key = KeyStore(url).load() if url else None
    if url and key and record.get("switch"):
        previous = KeyStore(url, recovery=True).load()
        if previous and record["switch"] == _switch_proof(url, previous, key, manifest):
            KeyStore(url).save(previous)
            key = previous
    if url and key and isinstance(backup, dict):
        payload = json.dumps([manifest, backup], sort_keys=True)
        if record.get("proof") == snapshot_id(url, key, "recovery\0" + payload):
            paths = (
                claude_settings_path(),
                codex_profile_path(),
                opencode_config_path(),
                state_dir() / "codex-models.json",
            )
            for path in paths:
                if str(path) not in backup or path.is_symlink() or not path.is_file():
                    continue
                old, digest = backup[str(path)]
                current = path.read_text(encoding="utf-8", errors="replace")
                if hashlib.sha256(current.encode()).hexdigest() == digest:
                    write_private(path, old)
    _clear_recovery()


def _restore_profile(path: Path, text: str, original: str | None) -> None:
    if path.is_symlink() or not path.is_file() or path.read_text(encoding="utf-8", errors="replace") != text:
        return
    if original is None:
        path.unlink()
    else:
        write_private(path, original)


@contextlib.contextmanager
def publish_profiles(changes: dict[Path, str]) -> Iterator[contextlib.ExitStack]:
    """Under the state lock, roll back changed files until the manifest rename commits them."""
    manifest = manifest_path()
    before = manifest.stat() if manifest.exists() else None
    for path in changes:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise SetupError(f"Expected a regular file at {tilde(path)}. Move it aside and retry.")
    originals = {
        path: path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None for path in changes
    }
    if any(originals[path] != text for path, text in changes.items()):
        _save_recovery(originals, changes)
    rollback = contextlib.ExitStack()
    finished = False
    try:
        for path, text in changes.items():
            original = originals[path]
            if original == text:
                continue
            rollback.callback(_restore_profile, path, text, original)
            write_private(path, text)
        yield rollback
        finished = True
    except BaseException:
        after = manifest.stat() if manifest.exists() else None
        if after is None or (before is not None and os.path.samestat(before, after)):
            rollback.close()
        finished = True
        raise
    finally:
        if finished:
            _clear_recovery()


KEY_REFRESH_NOTICE = "Launch each coding tool through Otari while online to save its model list for the new key."


def rotate_key(store: KeyStore, previous: str, key: str, *, expires_at: str | None, manage_url: str) -> None:
    """A new credential must discover its own models before offline use."""
    with publish_profiles({}) as rollback:
        store.replace(previous, key, rollback)
        if read_manifest().get("url") not in (None, store.url):
            return
        update_manifest(
            expires_at=expires_at,
            picker_generation=secrets.token_hex(16),
            opencode_snapshot=None,
            picker_snapshots=None,
            environment_picker=None,
            **({"manage_url": manage_url} if manage_url else {}),
        )


def update_manifest(**fields: Any) -> None:
    document = read_manifest()
    for name, value in fields.items():
        if value is None:
            document.pop(name, None)
        else:
            document[name] = value
    write_private(manifest_path(), json.dumps(document, indent=2) + "\n")


def claude_router_key(key: str) -> None:
    if "claude-code" not in (read_manifest().get("routing") or {}) or shutil.which("claude") is None:
        return
    subprocess.run(  # noqa: S603
        ["claude", "plugin", "configure", "otari-router@otari", "--values-stdin", "--json"],  # noqa: S607
        input=json.dumps({"otari_api_key": key}),
        text=True,
        capture_output=True,
        check=False,
    )


def receipts_on() -> bool:
    return bool(read_manifest().get("receipts"))


def _is_receipts_hook(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    try:
        argv = shlex.split(str(item.get("command", "")))
    except ValueError:
        return False
    return argv[1:] == _RECEIPT_ARGV and Path(argv[0].replace("\\", "/")).stem == "otari"


def _without_receipts_hook(entry: Any) -> Any:
    if not isinstance(entry, dict) or not isinstance(entry.get("hooks"), list):
        return entry
    kept = [item for item in entry["hooks"] if not _is_receipts_hook(item)]
    if len(kept) == len(entry["hooks"]):
        return entry
    return {**entry, "hooks": kept} if kept else None


def with_receipts(document: dict[str, Any], *, on: bool) -> dict[str, Any]:
    """The receipts hook entry carries `--task-only`, so it reports and enforces no guardrail."""
    document = json.loads(json.dumps(document))
    env = document.setdefault("env", {})
    hooks = document.setdefault("hooks", {})
    env.pop(RECEIPTS_ENV, None)
    # Every event, not only today's: an entry an earlier version put elsewhere goes too.
    for event in [name for name, entries in hooks.items() if isinstance(entries, list)]:
        kept = [entry for entry in map(_without_receipts_hook, hooks[event]) if entry is not None]
        if kept:
            hooks[event] = kept
        else:
            hooks.pop(event, None)
    if on:
        env[RECEIPTS_ENV] = RECEIPTS_MANAGED
        command = shlex.join([otari_binary_path(), *_RECEIPT_ARGV])
        for event, matcher in _RECEIPT_EVENTS.items():
            entry: dict[str, Any] = {"hooks": [{"type": "command", "command": command}]}
            hooks.setdefault(event, []).append({"matcher": matcher, **entry} if matcher else entry)
    if not hooks:
        del document["hooks"]
    return document


def resolve_url(url: str | None) -> str:
    chosen = url or os.environ.get("OTARI_URL") or read_manifest().get("url") or HOSTED_URL
    return str(chosen).rstrip("/")


def auth_headers(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def expiry_for(expiration: str, issued: dict[str, Any]) -> str | None:
    if issued.get("expires_in"):
        lifetime: timedelta | None = timedelta(seconds=int(issued["expires_in"]))
    else:
        lifetime = LIFETIMES.get(expiration)
    return None if lifetime is None else (datetime.now(UTC) + lifetime).isoformat(timespec="seconds")


def expiry_line(expires_at: str | None) -> str | None:
    if not expires_at:
        return None
    try:
        moment = datetime.fromisoformat(expires_at)
    except ValueError:
        return None
    days = (moment - datetime.now(UTC)).days
    when = moment.strftime("%Y-%m-%d")
    return f"Expires {when}" + (f" (in {days} days)" if days > 0 else "")


def is_expired(expires_at: str | None) -> bool:
    if not expires_at:
        return False
    try:
        return datetime.fromisoformat(expires_at) <= datetime.now(UTC)
    except ValueError:
        return False


def format_usd(amount: float) -> str:
    # Whole cents read as money; finer amounts keep six places so one small request visibly moves
    # the amount left.
    if round(amount, 2) == round(amount, 6):
        return f"${amount:.2f}"
    return f"${amount:.6f}"


def unreachable_error(url: str, detail: str | None = None) -> SetupError:
    return SetupError(
        detail or f"Could not reach Otari at {url}. Check the address and your connection.", reason="unreachable"
    )


def may_answer_later(status: int) -> bool:
    return status in (408, 429) or status >= 500  # noqa: PLR2004


def lists_limits(budget: Any) -> bool:
    return isinstance(budget, dict) and isinstance(budget.get("limits"), list)


def own_cap(budget: Any) -> dict[str, Any] | None:
    for limit in budget.get("limits", []) if isinstance(budget, dict) else []:
        if isinstance(limit, dict) and limit.get("scope") == "api_token" and limit.get("limit_usd") is not None:
            return dict(limit)
    return None
