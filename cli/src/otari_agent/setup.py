"""`otari setup`: one browser approval, then every coding tool on this machine works with Otari.

The command asks the gateway for a key through its OAuth app flow (PKCE, with a
loopback callback), so the only thing a person does is approve a spending limit
in the browser. The key is stored once, in the macOS Keychain or an owner-only
file, and each coding tool's settings refer to it by a command or an environment
variable rather than holding it.

Nothing the person already has is edited: every tool gets a settings file of
its own, and `otari claude`, `otari codex` and `otari opencode` start the tool
with it, so a plain `claude` or `codex` behaves as it did before.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import urlsplit, urlunsplit

import click
import httpx

from otari_agent import ui
from otari_agent._approval import (
    Approval as Approval,
)
from otari_agent._approval import (
    approve_key,
    busy_error,
    claim_waiter,
    clear_dead_pending,
    detaches,
    expiration_given,
    finish_waiter,
    last_setup,
    pending_approval,
    polished,
    record_pending,
    record_result,
    release_waiter_lock,
    require_cli_app,
    revoke_into,
    revoke_key,
    say_for,
    serve_callback,
    show_pending,
    stop_waiter,
    wait_in_place,
    waiter_lock,
    waiter_lock_path,
    wrapped,
)
from otari_agent._approval import (
    can_redraw as _can_redraw,
)
from otari_agent._approval import (
    clear_own_pending as _clear_own_pending,
)
from otari_agent._approval import (
    clock as _clock,
)
from otari_agent._approval import (
    state_lock as _state_lock,
)
from otari_agent._approval import (
    tty as _tty,
)
from otari_agent._common import (
    API_ROOT,
    DEFAULT_EXPIRATION,
    EXIT_NOT_SET_UP,
    EXPIRATIONS,
    HOSTED_URL,
    MIN_REQUEST_USD,
    NEXT_SETUP,
    NEXT_STATUS,
    READ_KEY_SCRIPT,
    RECEIPTS_ENV,
    RECEIPTS_MANAGED,
    auth_headers,
    claude_settings_path,
    codex_profile_path,
    expiry_for,
    expiry_line,
    fail_with_error,
    failure_payload,
    format_usd,
    home_dir,
    is_expired,
    lock_path,
    manifest_path,
    opencode_config_path,
    own_cap,
    pending_path,
    read_manifest,
    read_state,
    resolve_url,
    state_dir,
    tilde,
    unreachable_error,
    write_private,
)
from otari_agent._common import (
    O_NOFOLLOW as _O_NOFOLLOW,
)
from otari_agent._common import (
    KeyStore as KeyStore,
)
from otari_agent._common import (
    SetupError as SetupError,
)
from otari_agent._common import (
    claude_router_key as claude_router_key,
)
from otari_agent._common import (
    exit_code as _exit_code,
)
from otari_agent._common import (
    log_path as log_path,
)
from otari_agent._common import (
    receipts_on as receipts_on,
)
from otari_agent._common import (
    result_path as result_path,
)
from otari_agent._common import (
    update_manifest as update_manifest,
)
from otari_agent._common import (
    with_receipts as with_receipts,
)
from otari_agent._pi_tools import (
    PI_OTARI_MIN_VERSION,
    PI_OTARI_SOURCE,
    pi_otari_version,
    pi_package_listed,
    run_tool,
    tool_error,
)
from otari_agent.routing import routing_off_all

PI_OTARI = PI_OTARI_SOURCE
_READ_KEY = READ_KEY_SCRIPT
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

_home = home_dir
_state_dir = state_dir
_manifest_path = manifest_path
_pending_path = pending_path
_write_private = write_private
_read_state = read_state
_read_manifest = read_manifest
_claude_settings = claude_settings_path
_codex_profile = codex_profile_path
_opencode_config = opencode_config_path
_resolve_url = resolve_url
_auth = auth_headers
_unreachable = unreachable_error
_usd = format_usd
_own_cap = own_cap
_expiry_for = expiry_for
_expiry_line = expiry_line
_expired = is_expired
_tilde = tilde
_failure = failure_payload
_fail = fail_with_error
_serve_callback = serve_callback
_approve = approve_key
_wait_in_place = wait_in_place
_require_cli_app = require_cli_app
_revoke = revoke_key
_revoke_into = revoke_into
_polished = polished
_wrapped = wrapped
_detaches = detaches
_expiration_given = expiration_given
_waiter_lock = waiter_lock
_release_waiter_lock = release_waiter_lock
_stop_waiter = stop_waiter
_pending = pending_approval
_last_setup = last_setup
_record_pending = record_pending
_record_result = record_result
_clear_dead_pending = clear_dead_pending
_finish_waiter = finish_waiter
_say_for = say_for
_show_pending = show_pending
_busy = busy_error
_claim_waiter = claim_waiter

NO_LIMIT_LINE = "No spending limit on this key"
# The first request to a model that has to be loaded can take a while.
TEST_TIMEOUT_SEC = 180
TEST_MESSAGE = "Tell me one surprising fact about seals, in one sentence."
# Reasoning models think before the one-sentence fact, even at low effort.
TEST_MAX_TOKENS = 1024
# How many models a tool with a picker of its own is given to choose from.
OFFERED_MODELS = 7
# Open-weight models that code well, best first, as the hosted catalog names them.
CODING_MODELS = (
    "z-ai/glm-5.3",
    "moonshotai/kimi-k3.1-pro",
    "deepseek/deepseek-v4.1-flash-1017",
    "minimax/minimax-m3",
    "moonshotai/kimi-k3",
    "deepseek/deepseek-v4-pro",
    "z-ai/glm-5.2",
)
GUIDES = "https://docs.otari.ai/guides/integrations"
# What to say when a gateway refuses for insufficient funds without naming where to add them.
NO_FUNDS_WHERE = "Add funds in the dashboard's Billing page"
NO_FUNDS_NEXT = f"{NO_FUNDS_WHERE}, then run: otari setup"
# The gateway sends no signal that a request was served on free terms; this is the model it forces.
FREE_TERMS_MODEL = "gpt-oss-120b"
# Only the hosted service has a free first request and a Billing page to send people to.
HOSTED_URLS = (HOSTED_URL, "https://eu.api.otari.ai")
# How `otari status` turns the problem it found into the shared failure object.
_STATUS_PROBLEMS = {
    "no_key": ("not_set_up", NEXT_SETUP),
    "key_expired": ("not_set_up", NEXT_SETUP),
    "key_rejected": ("not_set_up", NEXT_SETUP),
    "unreachable": ("unreachable", NEXT_STATUS),
    "unexpected_answer": ("failed", NEXT_STATUS),
}


def _install_command() -> str:
    """How to install `otari` on this machine: Homebrew where there is one, PyPI otherwise."""
    if sys.platform != "win32" and shutil.which("brew"):
        return "brew install mozilla-ai/tap/otari"
    return "uv tool install otari-cli"


def _served(client: httpx.Client, url: str, key: str) -> list[str] | None:
    """The models the key may use, or None when Otari does not accept the key.

    Only a 401 says the key is dead. Any other trouble is Otari's, which a new key would not fix.
    """
    try:
        response = client.get(f"{url}{API_ROOT}/models", headers=_auth(key))
    except httpx.HTTPError:
        raise _unreachable(url) from None
    if response.status_code == httpx.codes.UNAUTHORIZED:
        return None
    if response.status_code != httpx.codes.OK:
        raise _unreachable(url, f"Otari at {url} answered HTTP {response.status_code}. Try again in a moment.")
    try:
        return [str(model["id"]) for model in response.json().get("data", []) if model.get("id")]
    except (ValueError, AttributeError, KeyError, TypeError):
        raise _unreachable(
            url, f"Otari at {url} sent a model list this could not read. Try again in a moment."
        ) from None


def _models(client: httpx.Client, url: str, key: str) -> list[str]:
    return _served(client, url, key) or []


_CLAUDE_ID = re.compile(r"(?:anthropic/)?claude-(opus|sonnet|haiku)-(\d+(?:[.-]\d+)*)")


def claude_families(served: list[str]) -> dict[str, str]:
    """The newest served Claude model of each of opus, sonnet and haiku, for the families the workspace serves."""
    newest: dict[str, tuple[tuple[int, ...], tuple[int, ...], str]] = {}
    for model in served:
        if not (found := _CLAUDE_ID.fullmatch(model)):
            continue
        parts = [int(part) for part in re.split(r"[.-]", found[2])]
        # A dated snapshot, such as claude-haiku-4-5-20251001, is that version, not a later one.
        version = tuple(part for part in parts if part < 10_000_000)  # noqa: PLR2004
        date = tuple(part for part in parts if part >= 10_000_000)  # noqa: PLR2004
        rank = (version, date, model)
        if found[1] not in newest or rank > newest[found[1]]:
            newest[found[1]] = rank
    return {family: rank[2] for family, rank in newest.items()}


def pick_models(served: list[str], wanted: str | None) -> list[str]:
    """The models to offer a tool, the default first; empty when the workspace serves none."""
    preferred = [model for model in CODING_MODELS if model in served]
    rest = [model for model in served if model not in preferred]
    offered = preferred + rest
    if wanted in offered:
        offered = [wanted] + [model for model in offered if model != wanted]
    return offered[:OFFERED_MODELS]


# A key without the usage:read scope gets a 403 from the budget route: it works, only its cap is unknown.
_KEY_WORKS = (httpx.codes.OK, httpx.codes.FORBIDDEN)


def _cause(error: httpx.HTTPError) -> str:
    """What stopped the connection, in the words someone can act on."""
    if isinstance(error, httpx.ProxyError):
        return "the proxy refused the connection"
    if isinstance(error, httpx.TimeoutException):
        return "the connection timed out"
    text = str(error).lower()
    if isinstance(error, httpx.ConnectError):
        markers = ("name or service", "nodename nor servname", "getaddrinfo", "name resolution")
        if any(marker in text for marker in markers):
            return "the name did not resolve (DNS)"
        if any(marker in text for marker in ("certificate", "ssl", "tls")):
            return "the TLS certificate was refused"
        if "proxy" in text:
            return "the proxy refused the connection"
        return "the connection was refused"
    return "the connection failed"


def _budget(client: httpx.Client, url: str, key: str) -> tuple[int, dict[str, Any]]:
    status, body, _ = _budget_result(client, url, key)
    return status, body


def _budget_result(client: httpx.Client, url: str, key: str) -> tuple[int, dict[str, Any], str]:
    """The key's own budget; status 0 and the cause when Otari cannot be reached."""
    try:
        response = client.get(f"{url}{API_ROOT}/key/budget", headers=_auth(key))
    except httpx.HTTPError as error:
        return 0, {}, _cause(error)
    body: Any = {}
    with contextlib.suppress(ValueError):
        body = response.json()
    return response.status_code, body if isinstance(body, dict) else {}, ""


def _limit_line(client: httpx.Client, url: str, key: str) -> str | None:
    status, body = _budget(client, url, key)
    if status != httpx.codes.OK:
        return None
    cap = _own_cap(body)
    if cap is None:
        return NO_LIMIT_LINE
    return f"{_usd(float(cap['remaining_usd']))} of {_usd(float(cap['limit_usd']))} left on this key"


def _spent_usd(client: httpx.Client, url: str, key: str, budget: dict[str, Any]) -> float | None:
    """Dollars this key has spent: its cap's use, else its last 30 days of requests."""
    cap = _own_cap(budget)
    if cap is not None and cap.get("used_usd") is not None:
        return float(cap["used_usd"])
    try:
        response = client.get(f"{url}{API_ROOT}/key/usage/summary", headers=_auth(key))
        if response.status_code == httpx.codes.OK:
            return float(response.json()["totals"]["cost"])
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None
    return None


def _asks_for_other_key(client: httpx.Client, url: str, key: str, limit: str, expiration_given: bool) -> str | None:
    """Say why a stored key does not match what the caller asked for, if it does not."""
    if expiration_given:
        return "You asked for a specific key lifetime"
    try:
        wanted = float(limit)
    except ValueError:
        return None
    status, body = _budget(client, url, key)
    if status != httpx.codes.OK:
        return f"The stored key may not read its own limit and you asked for {_usd(wanted)}"
    cap = _own_cap(body)
    if cap is None:
        return f"The stored key has no limit and you asked for {_usd(wanted)}"
    if abs(float(cap["limit_usd"]) - wanted) > 1e-9:
        return f"The stored key has a {_usd(float(cap['limit_usd']))} limit and you asked for {_usd(wanted)}"
    return None


@dataclass(frozen=True)
class TestResult:
    ok: bool
    model: str
    reply: str = ""
    cost_usd: float | None = None
    request_id: str | None = None
    error: str = ""
    no_funds: bool = False
    funding_url: str | None = None
    answered: str | None = None
    # No provider answered, so nothing was served.
    unavailable: bool = False
    # The gateway answered with a fallback of the model asked for.
    fell_back: bool = False

    @property
    def free_terms(self) -> bool:
        """Whether the answer looks like the free first request: the forced model answering another model's request.

        A request that named the forced model through any provider, or that a fallback served, is not that.
        """
        return (
            self.answered is not None
            and _model_name(self.answered) == FREE_TERMS_MODEL
            and not re.search(rf"(^|[/:]){re.escape(FREE_TERMS_MODEL)}$", self.model.lower())
            and not self.fell_back
        )


def _model_name(model: str) -> str:
    """The model's id with the one vendor prefix the forced model is spelled with, so `openai/` is optional."""
    return model.lower().removeprefix("openai/")


def _nothing_answered(status: int, detail: str) -> bool:
    """Whether a failure says no model provider answered: the gateway's own words, an empty body or a proxy's page."""
    stripped = detail.strip().lower()
    if "all upstream providers failed" in stripped:
        return True
    return status == httpx.codes.BAD_GATEWAY and (not stripped or stripped.startswith(("<!doctype", "<html")))


def _unavailable_message(error: str, *, tools_in_place: bool) -> str:
    """What a test request that no provider answered tells the person to do next."""
    if tools_in_place:
        return (
            f"{error} Your key and your tools' files are in place, only the test is missing. Try it again in a minute."
        )
    return f"{error} Your key is in place, only the test is missing. Try it again in a minute."


def _funding_refusal(response: httpx.Response) -> tuple[bool, str | None]:
    """Whether the gateway refused for insufficient funds, and where it says to add them.

    The error code header is the specific signal; an older gateway or a proxy that drops it leaves the wording.
    """
    detail = ""
    with contextlib.suppress(ValueError):
        detail = str(response.json().get("detail", ""))
    code = response.headers.get("Otari-Error-Code", "")
    if code != "insufficient_funds" and "insufficient funds" not in detail.lower():
        return False, None
    url = response.headers.get("Otari-Billing-Url")
    if url is None and (found := re.search(r"Add funds at (\S+)", detail)) is not None:
        url = found[1].rstrip(".")
    return True, url


def _test_request(client: httpx.Client, url: str, key: str, model: str) -> TestResult:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": TEST_MESSAGE}],
        "max_tokens": TEST_MAX_TOKENS,
        # gpt-oss, which free terms force, refuses "none"; "low" is the least every reasoning model takes.
        "reasoning_effort": "low",
    }
    try:
        response = client.post(
            f"{url}{API_ROOT}/chat/completions", headers=_auth(key), json=body, timeout=TEST_TIMEOUT_SEC
        )
        # A model that does not take the setting refuses the request, in whatever words its provider uses.
        if response.status_code in (httpx.codes.BAD_REQUEST, httpx.codes.UNPROCESSABLE_ENTITY):
            del body["reasoning_effort"]
            response = client.post(
                f"{url}{API_ROOT}/chat/completions", headers=_auth(key), json=body, timeout=TEST_TIMEOUT_SEC
            )
    except httpx.HTTPError as failure:
        return TestResult(ok=False, model=model, error=f"could not reach Otari ({type(failure).__name__})")
    request_id = response.headers.get("otari-request-id")
    if response.status_code != httpx.codes.OK:
        detail = ""
        with contextlib.suppress(ValueError):
            detail = str(response.json().get("detail", ""))
        no_funds, funding_url = _funding_refusal(response)
        unavailable = _nothing_answered(response.status_code, response.text if not detail else detail)
        return TestResult(
            ok=False,
            model=model,
            request_id=request_id,
            error="Otari could not get any model provider to answer the test request."
            if unavailable
            else detail or f"Otari answered {response.status_code}",
            no_funds=no_funds,
            funding_url=funding_url,
            unavailable=unavailable,
        )
    answered: str | None = None
    try:
        payload = response.json()
        reply = str(payload["choices"][0]["message"].get("content") or "").strip()
        if isinstance(payload.get("model"), str):
            answered = payload["model"]
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return TestResult(
            ok=False,
            model=model,
            request_id=request_id,
            error="Otari answered, but not with a reply this command can read",
        )
    cost: float | None = None
    if request_id:
        # The cost is a bonus: any trouble reading it just leaves it out.
        with contextlib.suppress(httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            # The usage row is written after the response, so it can trail it by a moment.
            for _ in range(8):
                usage = client.get(f"{url}{API_ROOT}/usage/requests/{request_id}", headers=_auth(key))
                if usage.status_code == httpx.codes.OK and usage.json().get("cost_usd") is not None:
                    cost = float(usage.json()["cost_usd"])
                    break
                time.sleep(0.5)
    answered = answered or response.headers.get("Otari-Model") or None
    return TestResult(
        ok=True,
        model=model,
        reply=reply,
        cost_usd=cost,
        request_id=request_id,
        answered=answered,
        fell_back=response.headers.get("Otari-Fallback", "").lower() == "true",
    )


# --------------------------------------------------------------------------- coding tools


@dataclass(frozen=True)
class Configured:
    """One coding tool's outcome: the files written for it and the command `otari <binary>` starts."""

    tool: str
    label: str
    binary: str
    files: list[Path]


@dataclass(frozen=True)
class Tool:
    id: str
    label: str
    binary: str
    guide: str


TOOLS: tuple[Tool, ...] = (
    Tool("claude-code", "Claude Code", "claude", f"{GUIDES}/claude-code"),
    Tool("codex", "Codex", "codex", f"{GUIDES}/codex"),
    Tool("opencode", "OpenCode", "opencode", f"{GUIDES}/opencode"),
    Tool("pi", "Pi", "pi", f"{GUIDES}/pi"),
)
# Tools Otari has a guide for and this command does not configure yet.
GUIDE_ONLY: tuple[Tool, ...] = (Tool("hermes", "Hermes", "hermes", f"{GUIDES}/hermes"),)


def _configure_claude_code(url: str, store: KeyStore, models: list[str], served: list[str] | None = None) -> Configured:
    model = models[0]
    settings = _claude_settings()
    claude = claude_families(served or models)
    document = {
        # Claude Code runs this to get the key, so the key is not in this file.
        "apiKeyHelper": store.helper(),
        "env": {
            "ANTHROPIC_BASE_URL": f"{url}/api",
            "ANTHROPIC_MODEL": model,
            # Background and subagent calls ask for these aliases. Each names the workspace's own model of
            # that Claude family, so a subagent router's pick holds; a family not served falls back to the default.
            "ANTHROPIC_DEFAULT_OPUS_MODEL": claude.get("opus", model),
            "ANTHROPIC_DEFAULT_SONNET_MODEL": claude.get("sonnet", model),
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": claude.get("haiku", model),
        },
        "modelPicker": {
            "replaceBuiltInOptions": True,
            "options": [{"model": name, "label": name} for name in models],
        },
    }
    if receipts_on():
        document = with_receipts(document, on=True)
    _write_private(settings, json.dumps(document, indent=2) + "\n")
    return Configured("claude-code", "Claude Code", "claude", [settings])


def _toml_string(value: str) -> str:
    return json.dumps(value)


def _configure_codex(url: str, store: KeyStore, models: list[str]) -> Configured:
    profile = _codex_profile()
    command, *arguments = store.helper_argv()
    lines = [
        "# Written by `otari setup`. Used only by `otari codex` (`codex --profile otari`).",
        f"model = {_toml_string(models[0])}",
        'model_provider = "otari"',
        "",
        "[model_providers.otari]",
        'name = "Otari"',
        f"base_url = {_toml_string(url + API_ROOT)}",
        'wire_api = "responses"',
        "",
        "# Codex runs this to get the key, so the key is not in this file.",
        "[model_providers.otari.auth]",
        f"command = {_toml_string(command)}",
        f"args = [{', '.join(_toml_string(argument) for argument in arguments)}]",
        "",
    ]
    _write_private(profile, "\n".join(lines))
    return Configured("codex", "Codex", "codex", [profile])


def _configure_opencode(url: str, store: KeyStore, models: list[str]) -> Configured:
    config = _opencode_config()
    document = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"otari/{models[0]}",
        "provider": {
            "otari": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Otari",
                "options": {"baseURL": f"{url}{API_ROOT}", "apiKey": "{env:OTARI_API_KEY}"},
                # Without a model listed, opencode answers "Provider not found".
                "models": {name: {} for name in models},
            }
        },
    }
    _write_private(config, json.dumps(document, indent=2) + "\n")
    return Configured("opencode", "OpenCode", "opencode", [config])


_CONFIGURE = {
    "claude-code": _configure_claude_code,
    "codex": _configure_codex,
    "opencode": _configure_opencode,
}


def _pi_otari_present() -> bool:
    """Whether pi has the pi-otari extension user-wide, in any spelling of its source, pinned or not."""
    return pi_otari_version() is not None or pi_package_listed(PI_OTARI)


def _configure_pi(previous: dict[str, Any] | None, say: Any) -> tuple[Configured, dict[str, Any]]:
    """Give pi the Otari provider by installing pi-otari, and record only an install this command made.

    pi reads the key and address from the environment `otari pi` starts it with, so no file is written.
    """
    installed = [source for source in (previous or {}).get("installed", []) if source == PI_OTARI]
    # A pi-otari that `routing on` installed is `otari pi`'s now, so logout removes it and `routing off` leaves it.
    routed = ((_read_manifest().get("routing") or {}).get("pi") or {}).get("installed", [])
    if PI_OTARI in routed and PI_OTARI not in installed:
        installed.append(PI_OTARI)
    if not _pi_otari_present():
        say(ui.dim(f"  Installing pi-otari in pi ({PI_OTARI})..."))
        done = run_tool(["pi", "install", PI_OTARI])
        if done.returncode != 0:
            raise tool_error("Installing pi-otari in pi", done)
        if PI_OTARI not in installed:
            installed.append(PI_OTARI)
    # An older pi-otari still serves `otari pi`; only routing's catalog-id candidates need the newer one.
    if (found := pi_otari_version()) is not None and found < PI_OTARI_MIN_VERSION:
        say(ui.dim("  Updating pi-otari for otari routing..."))
        done = run_tool(["pi", "update", PI_OTARI])
        if done.returncode != 0 or (pi_otari_version() or found) < PI_OTARI_MIN_VERSION:
            minimum = ".".join(map(str, PI_OTARI_MIN_VERSION))
            say(ui.warn(f"  pi-otari is older than {minimum}, which otari routing needs. Run: pi update {PI_OTARI}"))
    return Configured("pi", "Pi", "pi", []), {"installed": installed}


def _installed(tools: tuple[Tool, ...]) -> list[Tool]:
    return [tool for tool in tools if shutil.which(tool.binary) is not None]


# --------------------------------------------------------------------------- skills

SKILL_NAME = "otari-setup"
_SKILL_PATH = Path(__file__).parent / "skills" / SKILL_NAME / "SKILL.md"


def _skill_text() -> str | None:
    """The packaged skill, or None for a build that did not carry it."""
    try:
        return _SKILL_PATH.read_text(encoding="utf-8")
    except OSError:
        return None


def _skills_dir(tool_id: str) -> Path | None:
    """The user-level skills directory each tool documents, or None for a tool that has none."""
    if tool_id == "claude-code":
        return Path(os.environ.get("CLAUDE_CONFIG_DIR") or _home() / ".claude") / "skills"
    if tool_id == "codex":
        return Path(os.environ.get("CODEX_HOME") or _home() / ".codex") / "skills"
    if tool_id == "opencode":
        return Path(os.environ.get("XDG_CONFIG_HOME") or _home() / ".config") / "opencode" / "skills"
    if tool_id == "pi":
        return Path(os.environ.get("PI_CODING_AGENT_DIR") or _home() / ".pi" / "agent") / "skills"
    return None


def _lstat_mode(path: Path) -> int | None:
    """A path's own mode, without following a link at any point."""
    try:
        return path.lstat().st_mode
    except OSError:
        return None


def _sha256_file(path: Path) -> str | None:
    """The hash of a regular file, refusing to read through a link that replaced it."""
    try:
        descriptor = os.open(path, os.O_RDONLY | _O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(descriptor, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _write_skill(target: Path, text: str) -> None:
    # O_NOFOLLOW: a link placed here after the check is refused, never written through.
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | _O_NOFOLLOW, 0o644)
    # newline="\n": the recorded hash is of the LF text, so Windows must not translate it.
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _skill_record(records: list[Any], target: Path) -> dict[str, Any] | None:
    for record in records:
        if isinstance(record, dict) and record.get("path") == str(target):
            return record
    return None


def _install_skill(label: str, directory: Path, records: list[Any], say: Any) -> dict[str, Any] | None:
    """Write the skill into a tool's skills dir, never over one the person owns or has edited."""
    text = _skill_text()
    if text is None:
        return None
    folder = directory / SKILL_NAME
    target = folder / "SKILL.md"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    mode = _lstat_mode(folder)
    if mode is None:
        folder.mkdir(parents=True)
        _write_skill(target, text)
        return {"path": str(target), "sha256": digest, "created_dir": str(folder), "tool": label}
    record = _skill_record(records, target)
    # A link, a file where the folder belongs, or a folder this command did not create is the person's.
    if not stat.S_ISDIR(mode) or record is None or record.get("created_dir") != str(folder):
        say(ui.dim(f"  Kept your own otari-setup skill in {label}."))
        return None
    target_mode = _lstat_mode(target)
    if target_mode is not None and not stat.S_ISREG(target_mode):
        say(ui.dim(f"  Kept your own otari-setup skill in {label}."))
        return None
    if target_mode is not None and _sha256_file(target) != record.get("sha256"):
        say(ui.dim(f"  Kept your edited otari-setup skill in {label}."))
        return None
    _write_skill(target, text)
    return {"path": str(target), "sha256": digest, "created_dir": str(folder), "tool": label}


def _remove_skills(records: list[Any], say: Any) -> list[Path]:
    """Remove the skills this command installed, leaving any the person changed or replaced."""
    removed: list[Path] = []
    for record in records:
        if not isinstance(record, dict) or not record.get("path"):
            continue
        target = Path(str(record["path"]))
        folder = target.parent
        label = str(record.get("tool") or "this tool")
        folder_mode = _lstat_mode(folder)
        if folder_mode is None:
            continue
        if not stat.S_ISDIR(folder_mode):
            say(ui.dim(f"Left the otari-setup skill in {label}: it was changed."))
            continue
        target_mode = _lstat_mode(target)
        if target_mode is not None:
            if not stat.S_ISREG(target_mode) or _sha256_file(target) != record.get("sha256"):
                say(ui.dim(f"Left the otari-setup skill in {label}: it was changed."))
                continue
            target.unlink()
            removed.append(target)
        if record.get("created_dir") == str(folder):
            with contextlib.suppress(OSError):
                if not any(folder.iterdir()):
                    folder.rmdir()
                    removed.append(folder)
    return removed


# --------------------------------------------------------------------------- manifest


def _write_manifest(
    url: str,
    configured: list[Configured],
    model: str | None,
    *,
    expires_at: str | None = None,
    pi: dict[str, Any] | None = None,
    skills: list[dict[str, Any]] | None = None,
    manage_url: str = "",
) -> None:
    """Record this run; `routing`, `receipts`, the pi record and untouched skills carry over from the last one.

    `files` keeps what earlier runs wrote too, so `otari logout` removes the tools a narrower rerun skipped.
    """
    previous = _read_manifest()
    earlier = [str(name) for name in previous.get("files") or [] if isinstance(name, str)]
    files = sorted({*earlier, *(str(path) for item in configured for path in item.files)})
    document: dict[str, Any] = {"url": url, "model": model, "files": files, "expires_at": expires_at}
    # A key page recorded for another gateway says nothing about this one.
    if manage := manage_url or (previous.get("manage_url") if previous.get("url") == url else None):
        document["manage_url"] = manage
    if routing := previous.get("routing"):
        document["routing"] = routing
    if receipts := previous.get("receipts"):
        document["receipts"] = receipts
    if record := pi if pi is not None else previous.get("pi"):
        document["pi"] = record
    installed = {str(record["path"]): record for record in skills or [] if record.get("path")}
    kept = {
        str(record["path"]): record
        for record in previous.get("skills") or []
        if isinstance(record, dict) and record.get("path")
    }
    kept.update(installed)
    if kept:
        document["skills"] = [kept[path] for path in sorted(kept)]
    _write_private(_manifest_path(), json.dumps(document, indent=2) + "\n")


def _configured_tools() -> list[str]:
    present = {
        "Claude Code": _claude_settings(),
        "Codex": _codex_profile(),
        "OpenCode": _opencode_config(),
    }
    labels = [label for label, path in present.items() if path.exists()]
    return labels + (["Pi"] if "pi" in _read_manifest() else [])


def _written_files(store: KeyStore, configured: list[Configured]) -> list[Path]:
    """Every file `otari setup` leaves on this machine, the key file only where there is no Keychain."""
    paths = [path for item in configured for path in item.files]
    if not store.uses_keychain:
        paths.append(store._file)  # noqa: SLF001
    paths.append(_manifest_path())
    return paths


# --------------------------------------------------------------------------- commands


def _read_adopted_key() -> str:
    """The key to adopt, from piped stdin or a hidden prompt; never from an argument, never echoed."""
    if sys.stdin.isatty():
        key = click.prompt("Otari API key (input hidden)", hide_input=True, default="", show_default=False)
    else:
        key = sys.stdin.read()
    key = key.strip()
    if not key:
        raise SetupError("No key was given. Pipe it in, for example: pbpaste | otari setup --key")
    return key


@click.command("setup")
@click.option(
    "--url", help="The Otari API address. Also read from OTARI_URL. Default: the last one used, else otari.ai (US)."
)
@click.option(
    "--tool",
    "tools",
    multiple=True,
    type=click.Choice([tool.id for tool in TOOLS]),
    help="Configure only this tool. Repeat for several. Default: every supported tool installed here.",
)
@click.option("--limit", default=None, help="Spending limit in USD to suggest for the key. Default: no limit.")
@click.option(
    "--expiration",
    default=DEFAULT_EXPIRATION,
    show_default=True,
    type=click.Choice(EXPIRATIONS),
    help="Key lifetime to suggest. You can change both on the approval page.",
)
@click.option("--model", help="The model the tools start on. Default: the first coding model your workspace serves.")
@click.option("--new-key", is_flag=True, help="Ask for a new key even if a working one is stored.")
@click.option(
    "--key",
    "adopt",
    is_flag=True,
    help="Use a key you already have, read from stdin or a hidden prompt, instead of asking for a new one.",
)
@click.option("--no-browser", is_flag=True, help="Print the approval link without opening it.")
@click.option("--no-test", is_flag=True, help="Skip the test request.")
@click.option("--yes", is_flag=True, help="Accepted for scripts and agents. The command never asks a question.")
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
    help="Print the approval link and return; setup finishes in the background. Default when stdout is not a terminal.",
)
@click.option("--json", "as_json", is_flag=True, help="Print one JSON object when done. It never contains the key.")
@click.option("--verbose", is_flag=True, help="Also list every file setup wrote.")
def setup(
    url: str | None,
    tools: tuple[str, ...],
    limit: str | None,
    expiration: str,
    model: str | None,
    new_key: bool,
    adopt: bool,
    no_browser: bool,
    no_test: bool,
    yes: bool,
    wait: bool,
    no_wait: bool,
    as_json: bool,
    verbose: bool = False,
) -> None:
    """Connect this machine's coding tools to Otari with one browser approval.

    Creates a key (with the spending limit you approve, if any), stores it in
    your Keychain, writes a settings file for each coding tool found, and sends
    one test request. Your existing settings for those tools are left as they
    are. Run it again and it checks the stored key, rewrites each tool's files
    and sends one test request, without asking for a new key.

    With stdout not a terminal, or with --no-wait, it prints the approval link
    and returns at once; the setup finishes in the background, and
    `otari status` reports the outcome.
    """
    del yes
    if adopt and new_key:
        raise click.UsageError("--key and --new-key cannot be used together.")
    base = _resolve_url(url)
    if not adopt and _detaches(wait=wait, no_wait=no_wait):
        try:
            _start_waiter(
                base=base,
                tools=tools,
                limit=limit,
                expiration=expiration,
                expiration_given=_expiration_given(),
                model=model,
                new_key=new_key,
                no_browser=no_browser,
                no_test=no_test,
                as_json=as_json,
            )
        except SetupError as error:
            _fail(as_json, error)
        return
    # The checklist comes after the approval, so the browser step is the first thing a person is asked to do.
    choose_tools = _ask_tools if not adopt and _interactive(tools=tools, as_json=as_json, no_wait=no_wait) else None
    arguments: dict[str, Any] = {
        "url": url,
        "tools": tools,
        "limit": limit,
        "expiration": expiration,
        "model": model,
        "new_key": new_key,
        "adopt": adopt,
        "no_browser": no_browser,
        "no_test": no_test,
        "as_json": as_json,
        "verbose": verbose,
    }
    # This process is the detached waiter: it records how it ended for `otari status`.
    waiter = wait and not sys.stdout.isatty()
    if waiter:
        # Held for as long as this command runs, which is what tells every other command it is alive.
        try:
            _waiter_lock()
        except BlockingIOError:
            _fail(as_json, _busy())
    try:
        try:
            message = _connect(
                **arguments,
                record_link=_record_pending("setup", base) if waiter else None,
                choose_tools=choose_tools,
            )
        except SetupError as error:
            _record_result(ok=False, reason=error.reason, message=error.format_message(), next=error.next)
            if waiter:
                _clear_own_pending()
            _fail(as_json, error)
        except click.exceptions.Exit:
            raise
        except Exception as error:
            _record_result(ok=False, reason="failed", message=str(error))
            if waiter:
                _clear_own_pending()
            raise
        _record_result(ok=True, reason=None, message=message)
        if waiter:
            _clear_own_pending()
    finally:
        if waiter:
            _clear_own_pending()
            _release_waiter_lock()
            _clear_dead_pending()


_UP_KEYS = {"\x1b[A", "\x1bOA", "\xe0H", "\x00H", "k"}
_DOWN_KEYS = {"\x1b[B", "\x1bOB", "\xe0P", "\x00P", "j"}
_CANCEL_KEYS = {"\x1b", "q", "\x03"}
_CURSOR_HIDE = "\x1b[?25l"
_CURSOR_SHOW = "\x1b[?25h"


_CHECKLIST_MIN = 2  # fewer detected tools than this and there is nothing to choose between


def _cancelled() -> NoReturn:
    # Only the checklist cancels, and it runs after the approval: the key is stored and is reused next time.
    click.echo("Nothing was configured. Run otari setup again to choose tools.")
    raise click.exceptions.Exit(130)


def _fits(text: str) -> bool:
    try:
        text.encode(getattr(sys.stdout, "encoding", None) or "ascii")
    except UnicodeEncodeError:
        return False
    return True


def _ask_tools() -> tuple[str, ...]:
    """Ask which of the detected coding tools to set up, every one starting on."""
    found = _installed(TOOLS)
    if len(found) < _CHECKLIST_MIN:
        return ()
    if os.environ.get("TERM") == "dumb":
        return _ask_tools_plain(found)
    chosen = _checklist(found)
    return tuple(tool.id for tool in found if tool.id in chosen)


def _rows(frame: str) -> int:
    """How many terminal rows `frame` takes, counting lines a narrow terminal wraps."""
    width = max(shutil.get_terminal_size().columns, 1)
    return sum(max(1, -(-len(click.unstyle(line)) // width)) for line in frame.split("\n")[:-1])


def _checklist(found: list[Tool]) -> set[str]:
    """A keyboard checklist drawn in place; returns the ids left on, or exits 130 on cancel."""
    unicode_ok = _fits("✓›↑↓")
    tick, pointer, arrows = ("✓", "›", "↑↓") if unicode_ok else ("x", ">", "up/down")
    on = {tool.id for tool in found}
    cursor = 0
    warning = False
    drawn = 0

    def draw() -> str:
        rows = [ui.heading("Which coding tools should use Otari?")]
        for index, tool in enumerate(found):
            box = f"[{tick if tool.id in on else ' '}]"
            if index == cursor:
                rows.append(ui.accent(f"{pointer} {box} {tool.label}"))
            elif tool.id in on:
                rows.append(f"  {box} {tool.label}")
            else:
                rows.append(ui.dim(f"  {box} {tool.label}"))
        if warning:
            rows.append("  " + ui.warn("Pick at least one tool, or press esc to cancel."))
        else:
            rows.append(ui.dim(f"  {arrows} move   space toggle   a all   enter confirm"))
        return "\n".join(rows) + "\n"

    def show() -> None:
        nonlocal drawn
        frame = draw()
        drawn = _rows(frame)
        click.echo(frame, nl=False)

    def erase() -> None:
        click.echo(f"\x1b[{drawn}A\r\x1b[J", nl=False)

    click.echo(_CURSOR_HIDE, nl=False)
    try:
        show()
        while True:
            try:
                key = click.getchar()
            except (EOFError, KeyboardInterrupt):
                key = "\x03"
            if key in _CANCEL_KEYS:
                erase()
                _cancelled()
            was_warning, warning = warning, False
            if key in _UP_KEYS:
                cursor = (cursor - 1) % len(found)
            elif key in _DOWN_KEYS:
                cursor = (cursor + 1) % len(found)
            elif key == " ":
                on ^= {found[cursor].id}
            elif key.lower() == "a":
                on = set() if len(on) == len(found) else {tool.id for tool in found}
            elif key in ("\r", "\n"):
                if on:
                    erase()
                    answer = ", ".join(tool.label for tool in found if tool.id in on)
                    click.echo(f"{ui.good(tick)} {ui.dim('Which coding tools should use Otari?')}  {answer}\n")
                    return on
                warning = True
            elif not was_warning:
                continue
            erase()
            show()
    finally:
        click.echo(_CURSOR_SHOW, nl=False)


def _ask_tools_plain(found: list[Tool]) -> tuple[str, ...]:
    """The numbered question for a terminal that cannot redraw; an empty answer or a typo asks again."""
    click.echo(f"Found {len(found)} coding tools. Which should use Otari?")
    for number, tool in enumerate(found, 1):
        click.echo(f"  {number}  {tool.label}")
    click.echo("  a  All of them")
    while True:
        try:
            answer = input("Type numbers (1,3) or a: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            click.echo()
            _cancelled()
        if answer == "a":
            return tuple(tool.id for tool in found)
        picked = [part for part in re.split(r"[,\s]+", answer) if part]
        if picked and all(part.isdigit() and 1 <= int(part) <= len(found) for part in picked):
            chosen = {int(part) for part in picked}
            return tuple(tool.id for number, tool in enumerate(found, 1) if number in chosen)
        click.echo(f"Type numbers from 1 to {len(found)} separated by commas, or a.")


def _interactive(*, tools: tuple[str, ...], as_json: bool, no_wait: bool) -> bool:
    """A person at a terminal who named no tool: the one case where setup asks which to configure."""
    return not tools and not as_json and not no_wait and sys.stdin.isatty() and sys.stdout.isatty()


def _funds_next(record: dict[str, Any] | None) -> str:
    """Where a funding refusal says to add funds: the URL it named, else the billing page."""
    candidate = str((record or {}).get("next") or "")
    return candidate if candidate.startswith(("http://", "https://")) else NO_FUNDS_NEXT


def _worked_line(result: TestResult) -> str:
    """The test request's success line: who answered, and what, or that it sent no text."""
    who = result.answered or result.model
    if not result.reply:
        return ui.dim(f"{who} answered, but sent no text.")
    return ui.dim(f"{who} replied:")


def _is_hosted(base: str) -> bool:
    return base.rstrip("/").lower() in HOSTED_URLS


def _billing_page(manage_url: str | None) -> str | None:
    """The dashboard's Billing page, found beside the key page the gateway named; None when that is not one to trust."""
    if not manage_url:
        return None
    try:
        parts = urlsplit(manage_url)
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.netloc or not parts.path.endswith("/keys"):
        return None
    path = parts.path.removesuffix("/keys") + "/organization/billing"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


def _free_terms_notice(result: TestResult, *, billing: str | None, start: str | None) -> str:
    """What to say when the free first request's model answered: the tools' model may need funds or a plan."""
    where = f"Add funds at {billing}" if billing else NO_FUNDS_WHERE
    then = f"then run: {start}" if start else "then run: otari setup"
    lines = [
        "  " + ui.warn(f"This answer came from the free first request model ({result.answered})."),
        f"  Your account may need funds or a plan before {result.model} works.",
        f"  {where}, {then}",
    ]
    return "\n".join(lines)


def _funds_line(record: dict[str, Any] | None) -> str:
    candidate = str((record or {}).get("next") or "")
    if candidate.startswith(("http://", "https://")):
        return f"Add funds at {candidate}, then run: {NEXT_SETUP}"
    return NO_FUNDS_NEXT


def _waiter_argv(
    *,
    base: str,
    tools: tuple[str, ...],
    limit: str | None,
    expiration: str,
    expiration_given: bool,
    model: str | None,
    new_key: bool,
    no_browser: bool,
    no_test: bool,
    as_json: bool,
) -> list[str]:
    """The same command, waiting, run by the interpreter that is running this one."""
    argv = [sys.executable, "-m", "otari_agent.cli", "setup", "--wait", "--url", base]
    for tool in tools:
        argv += ["--tool", tool]
    if limit is not None:
        argv += ["--limit", limit]
    if model is not None:
        argv += ["--model", model]
    if expiration_given:
        argv += ["--expiration", expiration]
    if new_key:
        argv.append("--new-key")
    if no_browser:
        argv.append("--no-browser")
    if no_test:
        argv.append("--no-test")
    if as_json:
        argv.append("--json")
    return argv


def _start_waiter(
    *,
    base: str,
    tools: tuple[str, ...],
    limit: str | None,
    expiration: str,
    expiration_given: bool,
    model: str | None,
    new_key: bool,
    no_browser: bool,
    no_test: bool,
    as_json: bool,
) -> None:
    """Hand the approval to a detached process, print its link, and return before it can block the caller."""
    _claim_waiter(
        op="setup",
        base=base,
        amount=None,
        argv=_waiter_argv(
            base=base,
            tools=tools,
            limit=limit,
            expiration=expiration,
            expiration_given=expiration_given,
            model=model,
            new_key=new_key,
            no_browser=no_browser,
            no_test=no_test,
            as_json=as_json,
        ),
        say=_say_for(as_json),
        as_json=as_json,
        note=None,
        subject="Setup",
    )


def _connect(
    *,
    url: str | None,
    tools: tuple[str, ...],
    limit: str | None,
    expiration: str,
    model: str | None,
    new_key: bool,
    adopt: bool,
    no_browser: bool,
    no_test: bool,
    as_json: bool,
    verbose: bool = False,
    record_link: Any = None,
    choose_tools: Callable[[], tuple[str, ...]] | None = None,
) -> str:
    """Do the setup: approve a key, store it, write each tool's files, and send one test request."""
    adopted = _read_adopted_key() if adopt else None
    base = _resolve_url(url)
    store = KeyStore(base)
    say = _say_for(as_json)
    polished = _polished(as_json)

    # The title goes out before the first round trip, so the command answers at once on a slow connection.
    say(f"{ui.title('Otari setup')}  {ui.dim(base)}")
    if tools:
        # Only for tools named with --tool: a checklist choice is listed as each tool is configured.
        say(f"{ui.dim('Tools'.ljust(len('Otari setup')))}  {', '.join(t.label for t in TOOLS if t.id in tools)}")
    say()
    with httpx.Client(timeout=30, follow_redirects=False) as client:
        try:
            client.get(f"{base}{API_ROOT}/models").status_code
        except httpx.HTTPError:
            raise _unreachable(base) from None

        previous = _read_manifest()
        key: str | None
        expires_at: str | None = None
        manage_url = ""
        reused = replaced = False
        served_to_stored: list[str] | None = None
        if adopted is not None:
            status, _ = _budget(client, base, adopted)
            if status not in _KEY_WORKS:
                raise SetupError(
                    f"Otari at {base} did not accept that key (answered {status or 'nothing'}). Nothing was stored.",
                    reason="refused",
                )
            key = adopted
            store.save(key)
            claude_router_key(key)
            say(ui.done(f"The key ending in {ui.heading(key[-4:])} is stored in {store.where}."))
        else:
            stored = store.load()
            served_to_stored = _served(client, base, stored) if stored is not None else None
            working = served_to_stored is not None
            if stored is not None and not working:
                if _expired(previous.get("expires_at")):
                    say(
                        ui.warn(
                            f"The stored key expired on {str(previous['expires_at'])[:10]}, so this asks for a new one."
                        )
                    )
                else:
                    say(
                        ui.warn(
                            "Otari no longer accepts the stored key (revoked or expired), so this asks for a new one."
                        )
                    )
            key = None if new_key else stored
            reused = key is not None and working
            replaced = working and new_key
            if reused and key is not None:
                unset = click.core.ParameterSource.DEFAULT
                mismatch = _asks_for_other_key(
                    client,
                    base,
                    key,
                    limit or "",
                    click.get_current_context().get_parameter_source("expiration") is not unset,
                )
                if mismatch:
                    say(ui.warn(f"{mismatch}, so this asks for a new key."))
                    say(ui.dim("The stored key keeps working until you approve the new one."))
                    reused, replaced = False, True
            if reused:
                expires_at = previous.get("expires_at")
                say(ui.done(f"Already connected to {base}."))
                say(ui.dim(f"  Key stored in {store.where}, checked just now."))
                if (line := _expiry_line(expires_at)) is not None:
                    say(ui.dim(f"  {line}"))
            else:
                issuer = _require_cli_app(client, base)
                issued: dict[str, Any] = {}
                key, _scopes, manage_url = _approve(
                    client,
                    base,
                    issuer=issuer,
                    limit=limit,
                    expiration=expiration,
                    open_browser=not no_browser,
                    say=say,
                    issued=issued,
                    record_link=record_link,
                    choosing=choose_tools is not None and len(_installed(TOOLS)) >= _CHECKLIST_MIN,
                    polished=polished,
                )
                store.save(key)
                claude_router_key(key)
                expires_at = _expiry_for(expiration, issued)
                if polished:
                    # The live waiting line is erased and its row, already blank, takes the approved line.
                    if not _can_redraw():
                        say()
                    say(ui.done(f"Approved. The key ending in {ui.heading(key[-4:])}"))
                    say(_wrapped(f"Stored in {store.where}", indent=2, style=ui.dim))
                else:
                    say()
                    say(ui.done(f"Approved. The key ending in {ui.heading(key[-4:])} is stored in {store.where}."))
                if (line := _expiry_line(expires_at)) is not None:
                    say(ui.dim(f"  {line}"))
                if replaced:
                    say(
                        ui.dim(
                            "  The key it replaced still works. Revoke it in the dashboard if you no longer need it."
                        )
                    )
        assert key is not None  # noqa: S101
        limit_line = _limit_line(client, base, key)
        if limit_line:
            say(ui.dim(f"  {limit_line}"))
        say()

        if choose_tools is not None:
            tools = choose_tools()

        # A reused key already answered with its models; a new one asks.
        served = served_to_stored if reused and served_to_stored is not None else _models(client, base, key)
        offered = pick_models(served, model)
        if model and offered and offered[0] != model:
            say(ui.warn(f"Your workspace does not serve {model}, so the tools start on {offered[0]}."))
        selected = [tool for tool in TOOLS if tool.id in tools] if tools else _installed(TOOLS)
        configured: list[Configured] = []
        skills: list[dict[str, Any]] = []
        pi_record: dict[str, Any] | None = None
        if not offered:
            say(ui.warn("Your workspace serves no models yet, so no tool was configured."))
        else:
            say(ui.heading("Coding tools"))
            otari = _invocation()
            for tool in selected:
                if tool.id == "claude-code":
                    item = _configure_claude_code(base, store, offered, served)
                elif tool.id == "pi":
                    if shutil.which("pi") is None:
                        say(f"  {ui.skipped(ui.dim(f'{tool.label:<12} not installed: no `pi` command was found.'))}")
                        continue
                    try:
                        item, pi_record = _configure_pi(previous.get("pi"), say)
                    except SetupError as error:
                        say(f"  {ui.failed(ui.bad(f'{tool.label:<12} {error}'))}")
                        continue
                else:
                    item = _CONFIGURE[tool.id](base, store, offered)
                configured.append(item)
                # One row per tool: the skill rides on the tool's row, and a kept skill's note follows it.
                notes: list[str] = []
                directory = _skills_dir(item.tool)
                record = None
                if directory is not None:
                    record = _install_skill(item.label, directory, previous.get("skills") or [], notes.append)
                if record is not None:
                    skills.append(record)
                skill = ui.dim("  + otari-setup skill") if record is not None else ""
                say(f"  {ui.done(f'{tool.label:<12}')} {ui.command(f'{otari} {tool.binary}')}{skill}")
                for note in notes:
                    say(note)
            for tool in _installed(GUIDE_ONLY):
                say(f"  {ui.skipped(ui.dim(f'{tool.label:<12} not set up yet:'))} {ui.link(tool.guide)}")
            if not selected:
                say(ui.dim("  No supported coding tool found on this machine."))
            elif configured:
                say()
                say(ui.dim("  Your own settings for these tools were not changed."))
                if otari != "otari":
                    say(ui.dim("  To shorten those commands, install otari: ") + ui.accent(_install_command()))
            say()
        _write_manifest(
            base,
            configured,
            offered[0] if offered else None,
            expires_at=expires_at,
            pi=pi_record,
            skills=skills,
            manage_url=manage_url,
        )
        written = _written_files(store, configured)
        if verbose or not polished:
            say(ui.heading("Files rewritten" if reused else "Files written"))
            for path in written:
                say(ui.dim(f"  {_tilde(path) if polished else path}"))
            say()

        result: TestResult | None = None
        # Only the hosted service has a free first request, and a Billing page to add funds on.
        hosted = _is_hosted(base)
        billing = _billing_page(manage_url or str(_read_manifest().get("manage_url") or "")) if hosted else None
        start = f"{_invocation()} {configured[0].binary}" if configured else None
        if offered and not no_test:
            say(ui.heading("Test request ") + ui.dim(f"to {offered[0]}..."))
            result = _test_request(client, base, key, offered[0])
            if result.ok and polished:
                say("  " + ui.done("It worked. ") + _worked_line(result))
                if result.reply:
                    say(_wrapped(f'"{result.reply[:200]}"', indent=4))
                if result.cost_usd is not None:
                    say(ui.dim(f"  Cost {_usd(result.cost_usd)}"))
                # The approved block already said there is no limit.
                after = _limit_line(client, base, key)
                if after and after != NO_LIMIT_LINE:
                    say(ui.dim(f"  {after}"))
            elif result.ok:
                tail = f' "{result.reply[:200]}"' if result.reply else ""
                say("  " + ui.done("It worked. ") + _worked_line(result) + tail)
                if result.cost_usd is not None:
                    say(ui.dim(f"  Cost {_usd(result.cost_usd)}"))
                after = _limit_line(client, base, key)
                if after:
                    say(ui.dim(f"  {after}"))
            if result.ok and result.free_terms and hosted:
                say(_free_terms_notice(result, billing=billing, start=start))
            say()

    if polished and result is not None and result.ok and result.free_terms and hosted:
        say(ui.dim("Next: ") + "add funds or a plan, then " + ui.command(start or f"{_invocation()} setup"))
    elif polished and (result is None or result.ok):
        otari = _invocation()
        say(ui.dim("Next: ") + ui.command(f"{otari} {configured[0].binary}" if configured else f"{otari} status"))
    elif manage_url and not polished:
        say(ui.dim("See and revoke this key at ") + ui.link(manage_url))
    if result is not None and not result.ok:
        if result.no_funds:
            message = result.error
            if result.funding_url is None:
                message = f"{result.error} {NO_FUNDS_NEXT}"
            raise SetupError(message, reason="no_funds", next=result.funding_url or NO_FUNDS_NEXT)
        said = (
            _unavailable_message(result.error, tools_in_place=bool(configured)) if result.unavailable else result.error
        )
        raise SetupError(f"The test request failed: {said}", reason="test_failed")
    if as_json:
        click.echo(
            json.dumps(
                {
                    "ok": True,
                    "status": "ok",
                    "url": base,
                    "key_stored_in": store.where,
                    "key_reused": reused,
                    "already_connected": reused,
                    "limit": limit_line,
                    "expires_at": expires_at,
                    "files_written": [str(path) for path in written],
                    "model": offered[0] if offered else None,
                    "configured": [
                        {
                            "tool": item.tool,
                            "files": [str(path) for path in item.files],
                            "start": f"{_invocation()} {item.binary}",
                        }
                        for item in configured
                    ],
                    "test": None
                    if result is None
                    else {
                        "ok": result.ok,
                        "reply": result.reply,
                        "cost_usd": result.cost_usd,
                        "request_id": result.request_id,
                        "error": result.error,
                        "answered_model": result.answered,
                    },
                    "manage_url": manage_url or None,
                }
            )
        )
    return f"Already connected to {base}." if reused else f"Connected to {base}."


def _ephemeral_env(prefix: Path) -> bool:
    """Whether an environment is one uvx unpacks into its cache for a single run."""
    return any(part.startswith("archive-v") for part in prefix.parts)


def _quoted(path: str) -> str:
    if sys.platform == "win32":
        return f'"{path}"' if " " in path else path
    return shlex.quote(path)


def _invocation() -> str:
    """How this machine runs `otari`: by name when it stays on PATH, otherwise by this script's own path."""
    found = shutil.which("otari")
    # Under uvx the command is on PATH only while this run lasts, from the cache's own environment.
    if found is not None and not _ephemeral_env(Path(found).parent.parent):
        return "otari"
    script = Path(sys.argv[0]) if sys.argv and Path(sys.argv[0]).stem == "otari" else None
    if script is None:
        script = next(
            (c for c in (Path(sys.prefix) / "bin" / "otari", Path(sys.prefix) / "Scripts" / "otari.exe") if c.exists()),
            None,
        )
    if script is None:
        return " ".join([_quoted(sys.executable), "-m", "otari_agent.cli"])
    return _quoted(os.path.abspath(script))


# Replaced in tests: the launch commands hand the process over to the coding tool.
def _exec(binary: str, argv: list[str], env: dict[str, str]) -> None:
    """Replace this process with the tool, or on Windows run it and exit with its code.

    Windows has no exec: ``os.execvpe`` there spawns the tool and ends this process at once, and it can crash
    outright on an npm ``.cmd`` shim. Ctrl+C reaches the tool, which owns it, so this process ignores it.
    """
    if sys.platform != "win32":
        os.execvpe(binary, argv, env)  # noqa: S606 - the tool's own argv, no shell
    path = shutil.which(binary, path=env.get("PATH")) or binary
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    code = subprocess.run([path, *argv[1:]], env=env, check=False).returncode  # noqa: S603 - no shell
    raise SystemExit(code)


def _refuse_an_unpayable_key(base: str, key: str) -> None:
    """Stop before a tool starts on a key that cannot pay for one request; a read that fails still starts it."""
    try:
        with httpx.Client(timeout=10) as client:
            status, budget = _budget(client, base, key)
    except httpx.HTTPError:
        return
    cap = _own_cap(budget) if status == httpx.codes.OK else None
    if cap is None:
        return
    remaining = round(float(cap["remaining_usd"]), 6)
    if remaining >= MIN_REQUEST_USD:
        return
    raise SetupError(
        f"This key has {_usd(remaining)} of its {_usd(float(cap['limit_usd']))} limit left, "
        "not enough for a request. Raise it: otari limit <usd>",
        reason="limit_reached",
    )


@contextlib.contextmanager
def _launching() -> Iterator[None]:
    """Report a launcher's failure with the exit code the shared table gives its reason."""
    try:
        yield
    except SetupError as error:
        click.echo(ui.failed(error.format_message()), err=True)
        raise click.exceptions.Exit(_exit_code(error.reason)) from None


def _launch(tool: Tool, config: Path, arguments: list[str], *, needs_key_in_env: bool = False) -> None:
    """Start a coding tool on Otari with the settings `otari setup` wrote for it."""
    url = _read_manifest().get("url")
    key = KeyStore(str(url)).load() if url else None
    if not url or key is None or not config.exists():
        raise SetupError(f"{tool.label} is not set up for Otari on this machine. Run: otari setup")
    if shutil.which(tool.binary) is None:
        raise SetupError(
            f"{tool.label} is not installed: no `{tool.binary}` command was found. Install it, then run: otari setup"
        )
    _refuse_an_unpayable_key(str(url), key)
    env = dict(os.environ)
    if needs_key_in_env:
        # Only for a tool that can read its key no other way; the others run a command for it.
        env["OTARI_API_KEY"] = key
        env["OPENCODE_CONFIG"] = str(config)
    _exec(tool.binary, [tool.binary, *arguments], env)


# Everything after the command name belongs to the tool, its own --help included.
_PASS_THROUGH = {"ignore_unknown_options": True, "allow_extra_args": True, "help_option_names": []}
_BY_ID = {tool.id: tool for tool in TOOLS}


@click.command("claude", context_settings=_PASS_THROUGH)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def claude(arguments: tuple[str, ...]) -> None:
    """Start Claude Code on Otari. Arguments go to `claude` unchanged."""
    with _launching():
        settings = _claude_settings()
        _launch(_BY_ID["claude-code"], settings, ["--settings", str(settings), *arguments])


@click.command("codex", context_settings=_PASS_THROUGH)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def codex(arguments: tuple[str, ...]) -> None:
    """Start Codex on Otari. Arguments go to `codex` unchanged."""
    with _launching():
        _launch(_BY_ID["codex"], _codex_profile(), ["--profile", "otari", *arguments])


@click.command("opencode", context_settings=_PASS_THROUGH)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def opencode(arguments: tuple[str, ...]) -> None:
    """Start OpenCode on Otari. Arguments go to `opencode` unchanged."""
    with _launching():
        _launch(_BY_ID["opencode"], _opencode_config(), list(arguments), needs_key_in_env=True)


@click.command("pi", context_settings=_PASS_THROUGH)
@click.argument("arguments", nargs=-1, type=click.UNPROCESSED)
def pi(arguments: tuple[str, ...]) -> None:
    """Start pi on Otari with this machine's key. Arguments go to `pi` unchanged.

    Needs the pi-otari extension, which `otari setup` installs. A key saved in pi with `/login otari`
    takes precedence over this one.
    """
    with _launching():
        url = _read_manifest().get("url")
        key = KeyStore(str(url)).load() if url else None
        if not url or key is None:
            raise SetupError("pi is not set up for Otari on this machine. Run: otari setup")
        if shutil.which("pi") is None:
            raise SetupError("pi is not installed: no `pi` command was found. Install it, then run: otari setup")
        if not _pi_otari_present():
            raise SetupError("pi has no Otari provider: the pi-otari extension is not installed. Run: otari setup")
        _refuse_an_unpayable_key(str(url), key)
        env = {**os.environ, "OTARI_BASE_URL": f"{url}{API_ROOT}", "OTARI_API_KEY": key}
        if receipts_on():
            env.setdefault(RECEIPTS_ENV, RECEIPTS_MANAGED)
        # pi lists a discovered model only once it is scoped in or named here.
        if "OTARI_MODELS" not in env:
            named: list[str] = []
            with contextlib.suppress(httpx.HTTPError, ValueError, SetupError), httpx.Client(timeout=10) as client:
                named = _models(client, str(url), key)
            candidates = (_read_manifest().get("routing") or {}).get("pi", {}).get("candidates", {})
            named += [name for name in candidates if name not in named]
            if named:
                env["OTARI_MODELS"] = ",".join(named)
        pi_dir = Path(os.environ.get("PI_CODING_AGENT_DIR") or _home() / ".pi" / "agent")
        with contextlib.suppress(OSError, ValueError):
            if "otari" in json.loads((pi_dir / "auth.json").read_text(encoding="utf-8")):
                click.echo(
                    "pi has its own saved Otari login, which it uses instead of this machine's key. "
                    "Run /logout otari in pi to use this one.",
                    err=True,
                )
        _exec("pi", ["pi", *arguments], env)


def _installed_as(parts: tuple[str, ...], folder: str) -> str:
    """The distribution an install is filed under: this one was called otari-agent before it reached PyPI."""
    # The last one: the folder is the one the installer's own directory ends in, whatever a parent is called.
    at = max((i for i, part in enumerate(parts) if part == folder), default=-1)
    named = parts[at + 1] if 0 <= at < len(parts) - 1 else ""
    return named if named in ("otari-cli", "otari-agent") else "otari-cli"


def _uninstall_hint() -> str:
    """How to remove this install, judged from the interpreter that is running it. Never run."""
    # The venv path names the install; a uv tool's python is a link into uv's own runtimes.
    for path in (Path(sys.executable), Path(sys.executable).resolve()):
        parts = path.parts
        if "uv" in parts and "tools" in parts:
            return f"uv tool uninstall {_installed_as(parts, 'tools')}"
        if "Cellar" in parts:
            return "brew uninstall otari"
        if parts[1:3] == ("snap", "otari"):
            return "sudo snap remove otari"
        if "pipx" in parts:
            return f"pipx uninstall {_installed_as(parts, 'venvs')}"
    return "remove it the way you installed it"


@click.command("logout")
@click.option("--url", help="The Otari API address. Default: the one the last setup used.")
def logout(url: str | None) -> None:
    """Revoke the stored key and remove everything `otari setup` wrote."""
    base = _resolve_url(url)
    store = KeyStore(base)
    key = store.load()
    removed: list[Path] = []
    # Before the key is revoked: a waiter left running would mint a new one after this command.
    stopped = False
    if _state_dir().exists():
        with _state_lock():
            stopped = _stop_waiter()
    if stopped:
        click.echo(ui.done("Stopped the approval waiting in the background."))
    # A tool that is gone or will not uninstall only warns: the key is still revoked below.
    routing_off_all(click.echo)
    # The revoke round trip runs while the pi removals below wait on their own commands, which never raise.
    revoke_answers: list[bool] = []
    revoking = threading.Thread(target=_revoke_into, args=(revoke_answers, base, key)) if key is not None else None
    if revoking is not None:
        revoking.start()
    manage_url = str(_read_manifest().get("manage_url") or f"{base}/keys")
    # Only what setup installed: a pi-otari the user already had stays.
    pi_installed = (_read_manifest().get("pi") or {}).get("installed", [])
    if pi_installed and shutil.which("pi") is not None:
        for source in pi_installed:
            if run_tool(["pi", "remove", source]).returncode == 0:
                click.echo(ui.done("Removed pi-otari, which otari setup had installed in pi."))
            else:
                click.echo(ui.warn(f"Could not remove pi-otari from pi. Run: pi remove {source}"))
    if revoking is not None:
        revoking.join()
        if not store.uses_keychain and store._file.exists():  # noqa: SLF001
            removed.append(store._file)  # noqa: SLF001
        store.forget()
        if revoke_answers == [True]:
            click.echo(ui.done("The key is revoked and removed from this machine."))
        else:
            click.echo(ui.warn("The key is removed from this machine, but the revoke did not reach Otari."))
            click.echo(ui.dim("  It may still work. Revoke it at ") + ui.link(manage_url))
        if store.uses_keychain:
            click.echo(ui.dim(f"  Removed from {store.where}"))
    skill_records = _read_manifest().get("skills") or []
    candidates = [Path(name) for name in _read_manifest().get("files", [])] + [
        _manifest_path(),
        _pending_path(),
        result_path(),
        log_path(),
        lock_path(),
        waiter_lock_path(),
    ]
    for path in candidates:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
            removed.append(path)
    removed.extend(_remove_skills(skill_records, click.echo))
    for folder in (_state_dir() / "keys", _state_dir()):
        # Only when empty: anything else in there is not this command's to remove.
        with contextlib.suppress(OSError):
            folder.rmdir()
    if removed:
        click.echo(ui.heading("Files removed"))
        for path in removed:
            click.echo(ui.dim(f"  {_tilde(path) if _tty() else path}"))
    else:
        click.echo(ui.dim("No files from otari setup were found."))
    click.echo()
    click.echo("To remove the otari command itself, run: " + ui.command(_uninstall_hint()))


@click.command("status")
@click.option("--url", help="The Otari API address. Default: the one the last setup used.")
@click.option("--json", "as_json", is_flag=True, help="Print one JSON object.")
def status(url: str | None, as_json: bool) -> None:
    """Show whether this machine is connected to Otari, and what the key can still spend.

    Makes no paid request. Exits 0 when connected and 1 when no key is stored, Otari rejects it, or a
    background run is still at work. A background run that ended badly fails it with that run's code.
    """
    manifest = _read_manifest()
    if url:
        source = "--url"
    elif os.environ.get("OTARI_URL"):
        source = "OTARI_URL"
    elif manifest.get("url"):
        source = "saved setup"
    else:
        source = ""
    base = url or os.environ.get("OTARI_URL") or manifest.get("url")
    base = str(base).rstrip("/") if base else ""
    store = KeyStore(base) if base else None
    key = store.load() if store else None
    # Any live waiter for this address, published or not: a run still starting is not a finished one.
    pending = _pending(published=False)
    if pending is not None and base and str(pending.get("base") or "") != base:
        pending = None
    last = _last_setup()
    report: dict[str, Any] = {
        "connected": False,
        "pending_approval": None
        if pending is None
        else {"url": pending.get("url") or None, "expires_at": pending.get("expires_at"), "op": pending.get("op")},
        "last_setup": None
        if last is None
        else {
            "ok": bool(last.get("ok")),
            "reason": last.get("reason"),
            "message": last.get("message"),
            "finished_at": last.get("finished_at"),
        },
        "url": base or None,
        "key_stored": key is not None,
        "key_stored_in": store.where if store and key is not None else None,
        "limit_usd": None,
        "limit_known": False,
        "remaining_usd": None,
        "spent_usd": None,
        "expires_at": manifest.get("expires_at"),
        "tools": _configured_tools(),
        "routing": sorted(manifest.get("routing") or {}),
        "problem": None,
    }
    if pending is not None:
        # One block, one next step: the lines below would contradict it. A caller polling for the outcome keeps
        # polling while the reason is `pending`, so a waiter still at work is reported as one.
        left = datetime.fromisoformat(str(pending["expires_at"])) - datetime.now(UTC)
        link = str(pending.get("url") or "")
        if not link:
            message = f"Still running in the background. Run {NEXT_STATUS} again in a few seconds."
        elif pending.get("op") == "limit":
            message = (
                f"A raise of the limit to {_usd(float(pending.get('amount') or 0))} is waiting for approval. "
                f"The current key keeps working until then. After approving, run {NEXT_STATUS} again."
            )
        else:
            message = f"Not connected yet. After approving, run {NEXT_STATUS} again."
        if as_json:
            click.echo(json.dumps({"ok": False, "reason": "pending", "message": message, "next": NEXT_STATUS}))
        elif link:
            click.echo(
                "\n".join(
                    [
                        ui.heading("Approval pending") + ui.dim(f" ({_clock(left.total_seconds())} left)"),
                        f"  {ui.link(link)}",
                        "  " + ui.dim("Approve it in the browser."),
                        message.replace(NEXT_STATUS, ui.command(NEXT_STATUS)),
                    ]
                )
            )
        else:
            click.echo(message.replace(NEXT_STATUS, ui.command(NEXT_STATUS)))
        raise click.exceptions.Exit(EXIT_NOT_SET_UP)
    notices: list[str] = []
    no_funds = last is not None and not last.get("ok") and last.get("reason") == "no_funds"
    what = "limit change" if (last or {}).get("op") == "limit" else "setup"
    if last is not None and not no_funds:
        if last.get("ok"):
            notices.append(ui.done(f"The last {what} finished."))
        else:
            notices.append(ui.failed(ui.bad(f"The last {what} failed: {last.get('message')}")))
            notices.append("  Next: " + ui.command(str(last.get("next") or NEXT_SETUP)))
    if notices:
        notices.append("")
    lines: list[str] = []
    if not base or key is None or store is None:
        report["problem"] = "no_key"
        lines.append(f"Not connected: no key is stored{f' for {base}' if base else ''}.")
    else:
        with httpx.Client(timeout=30, follow_redirects=False) as client:
            code, budget, cause = _budget_result(client, base, key)
            if code == 0:
                report["problem"] = "unreachable"
                lines.append(f"Could not reach Otari at {base}: {cause}.")
            elif code == httpx.codes.UNAUTHORIZED:
                if _expired(report["expires_at"]):
                    report["problem"] = "key_expired"
                    lines.append(f"The stored key expired on {str(report['expires_at'])[:10]}.")
                else:
                    report["problem"] = "key_rejected"
                    lines.append("Otari rejected the stored key (revoked or expired).")
            elif code not in _KEY_WORKS:
                report["problem"] = "unexpected_answer"
                lines.append(f"Otari answered {code} when asked about the key.")
            elif code != httpx.codes.OK:
                report["connected"] = True
                report["spent_usd"] = _spent_usd(client, base, key, {})
            else:
                report["connected"] = True
                report["limit_known"] = True
                cap = _own_cap(budget)
                if cap is not None:
                    report["limit_usd"] = float(cap["limit_usd"])
                    report["remaining_usd"] = float(cap["remaining_usd"])
                report["spent_usd"] = _spent_usd(client, base, key, budget)
                if _expired(report["expires_at"]):
                    # The server still accepts it: the approval page changed the lifetime.
                    report["expires_at"] = None
    failure: dict[str, Any] | None = None
    address = f"{base} (from {source})" if base and source else base
    if report["connected"]:
        spent = report["spent_usd"]
        if not report["limit_known"]:
            limit = "unknown: this key may not read its own limit"
        elif report["limit_usd"] is None:
            limit = NO_LIMIT_LINE + (f" ({_usd(spent)} spent in the last 30 days)" if spent is not None else "")
        else:
            limit = f"{_usd(report['remaining_usd'])} of {_usd(report['limit_usd'])} left" + (
                f" ({_usd(spent)} spent)" if spent is not None else ""
            )
        routed = {"claude-code": "Claude Code", "pi": "pi"}
        rows = [
            ("Address", address),
            ("Key", f"stored in {report['key_stored_in']}"),
            ("Limit", limit),
        ]
        if (expiry := _expiry_line(report["expires_at"])) is not None:
            rows.append(("Expires", expiry.removeprefix("Expires ")))
        rows.append(("Tools", ", ".join(report["tools"]) or "none configured"))
        rows.append(
            ("Routing", ", ".join(routed.get(tool, tool) for tool in report["routing"]) or "off (otari routing on)")
        )
        if manifest.get("manage_url"):
            rows.append(("Manage", str(manifest["manage_url"])))
        lines = [ui.done(ui.heading("Connected"))] + [f"  {ui.dim(f'{label:<8}')} {value}" for label, value in rows]
        if no_funds:
            where = _funds_line(last)
            failure = {
                "ok": False,
                "reason": "no_funds",
                "message": f"No funds: the last test request failed for insufficient funds. {where}",
                "next": _funds_next(last),
            }
            lines.append(ui.failed(ui.bad("No funds: the last test request failed for insufficient funds.")))
            lines.append(where)
        remaining = report["remaining_usd"]
        if remaining is not None and round(float(remaining), 6) < MIN_REQUEST_USD:
            used_up = f"Limit used up: {_usd(float(remaining))} of {_usd(float(report['limit_usd']))} left"
            failure = {
                "ok": False,
                "reason": "limit_reached",
                "message": f"{used_up}. Run: otari limit <usd>",
                "next": "otari limit <usd>",
            }
            lines.append(ui.failed(ui.bad(used_up)))
            lines.append("Run: " + ui.command("otari limit <usd>"))
        if failure is None and last is not None and not last.get("ok") and not no_funds:
            # A working key does not make a denied or failed background run a success.
            failure = _failure(
                str(last.get("reason") or "failed"),
                f"The last {what} failed: {last.get('message')}",
                str(last.get("next") or NEXT_SETUP),
            )
    else:
        lead = lines[0] if lines else "Not connected."
        reason, next_command = _STATUS_PROBLEMS.get(str(report["problem"]), ("failed", NEXT_STATUS))
        if report["problem"] == "unreachable":
            failure = {
                "ok": False,
                "reason": reason,
                "message": f"{lead} Check that Otari is running at {base}, then run {NEXT_STATUS} again.",
                "next": next_command,
            }
        else:
            failure = _failure(reason, lead, next_command)
        lines = [ui.failed(ui.bad(str(failure["message"])))]
        if base:
            lines.append(f"  {ui.dim(f'{"Address":<8}')} {address}")
    if notices:
        lines = notices + lines
    if as_json:
        click.echo(json.dumps({**report, "ok": True}) if failure is None else json.dumps(failure))
    else:
        click.echo("\n".join(lines))
    if failure is not None:
        raise click.exceptions.Exit(_exit_code(str(failure["reason"])))
