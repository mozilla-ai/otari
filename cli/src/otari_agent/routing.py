"""`otari routing`: let Otari pick the model each new subagent starts on, in Claude Code and pi.

`otari setup` connects the tools; this turns on the subagent router for them. In Claude Code that is the
`otari-router` plugin, installed for every session, plain `claude` included: Otari picks among Claude Code's own
haiku, sonnet and opus. In pi it is the pi-otari extension with pi-subagents, and the models to choose among are
named in pi's settings. Each pick is one decision call billed to this machine's Otari key.

What `routing on` adds is recorded in Otari's setup file, so `routing off` and `otari logout` remove exactly that
and nothing the person had before.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import httpx

from otari_agent import ui
from otari_agent.claude_code_paths import claude_user_settings_path
from otari_agent.setup import (
    API_ROOT,
    EXIT_UNREACHABLE,
    MIN_REQUEST_USD,
    KeyStore,
    SetupError,
    _approve,
    _auth,
    _expiry_for,
    _home,
    _read_manifest,
    _require_cli_app,
    _resolve_url,
    _revoke,
    _unreachable,
    claude_router_key,
    update_manifest,
)

# How long the key this asks for when the stored one may not use the router lives.
_ROUTING_KEY_LIFETIME = "30-days"
PLUGIN = "otari-router@otari"
MARKETPLACE = "mozilla-ai/otari"
# What the marketplace is called once added: the name its own marketplace file declares.
MARKETPLACE_NAME = PLUGIN.split("@", 1)[1]
PI_EXTENSIONS = ("npm:@mozilla-ai/pi-otari", "npm:pi-subagents")
PI_MIN_VERSION = (0, 99, 0)
# The first pi-otari that takes a candidate by its catalog id, such as alibaba/qwen3.6.
PI_OTARI_MIN_VERSION = (0, 9, 0)
# What each candidate is for, simplest work first. Two candidates take the first and the last.
TIERS = (
    "Simple, mechanical work: find, search, read and report.",
    "Moderate reasoning: contained code changes, tests.",
    "Hard reasoning: design choices, subtle bugs, large refactors.",
)
# How the output names the kind of task each candidate takes.
_TASKS = {TIERS[0]: "simple", TIERS[1]: "moderate", TIERS[2]: "hard"}
_TASK_WIDTH = max(map(len, _TASKS.values()))
# The gateway's default candidates for Claude Code, shown when its answer does not list them.
CLAUDE_MODELS = ("haiku", "sonnet", "opus")
# The probe's task reads as simple work, so a router that answers shows its cheapest pick.
PROBE_TASK = "Find where the config file is read and report the function names."
TOOL_IDS = ("claude-code", "pi")
_LABELS = {"claude-code": "Claude Code", "pi": "pi"}
_BINARIES = {"claude-code": "claude", "pi": "pi"}

# Replaced in tests: every change to a tool goes through its own CLI.
_run = subprocess.run


@dataclass(frozen=True)
class Probe:
    """What the gateway said when asked for one recommendation."""

    status: int
    model: str | None = None
    detail: str = ""
    probabilities: dict[str, float] | None = None


def _pi_dir() -> Path:
    return Path(os.environ.get("PI_CODING_AGENT_DIR") or _home() / ".pi" / "agent")


def _pi_settings() -> Path:
    return _pi_dir() / "settings.json"


def _tool(argv: list[str], *, stdin: str = "") -> subprocess.CompletedProcess[str]:
    # An open stdin makes pi wait for input forever, so every tool gets a closed one.
    return _run(argv, input=stdin, text=True, capture_output=True, check=False)  # noqa: S603


def _fail(what: str, done: subprocess.CompletedProcess[str]) -> SetupError:
    detail = (done.stderr or done.stdout or "").strip().splitlines()
    return SetupError(f"{what} failed: {detail[-1] if detail else f'exit {done.returncode}'}")


# --------------------------------------------------------------------------- the gateway


def _probe(client: httpx.Client, base: str, key: str, tool: str, candidates: dict[str, str] | None) -> Probe:
    """Ask for one recommendation, as the tool would at a spawn. One decision call, billed to the key."""
    body: dict[str, Any] = {
        "harness": tool,
        "session_id": f"otari-routing-check-{uuid.uuid4()}",
        "tool_use_id": "otari-routing-check",
        "agent_type": "Explore",
        "description": "Check that subagent routing works",
        "prompt": PROBE_TASK,
        "parent_model": next(iter(candidates)) if candidates else "opus",
    }
    if candidates:
        body["candidates"] = candidates
    try:
        response = client.post(f"{base}{API_ROOT}/routing/recommend", json=body, headers=_auth(key), timeout=30)
    except httpx.HTTPError:
        raise _unreachable(base) from None
    try:
        answer = response.json()
    except ValueError:
        answer = {}
    detail = answer.get("detail") if isinstance(answer, dict) else None
    model = answer.get("model") if isinstance(answer, dict) else None
    # Its keys are the models the router chose among, which an operator may have changed from the defaults.
    odds = answer.get("probabilities") if isinstance(answer, dict) else None
    return Probe(
        response.status_code,
        model if isinstance(model, str) else None,
        str(detail or ""),
        odds if isinstance(odds, dict) and odds else None,
    )


def _served(client: httpx.Client, base: str, key: str) -> list[tuple[str, float]]:
    """The workspace's models with what a million input and output tokens cost together."""
    try:
        response = client.get(f"{base}{API_ROOT}/models", headers=_auth(key))
    except httpx.HTTPError:
        raise _unreachable(base) from None
    if response.status_code == httpx.codes.UNAUTHORIZED:
        raise SetupError("Otari no longer accepts the stored key. Run otari setup again.")
    if response.status_code != httpx.codes.OK:
        raise _unreachable(base, f"Otari at {base} answered HTTP {response.status_code}. Try again in a moment.")
    served = []
    try:
        for model in response.json().get("data", []):
            pricing = model.get("pricing") or {}
            price = float(pricing.get("input_price_per_million") or 0) + float(
                pricing.get("output_price_per_million") or 0
            )
            served.append((str(model["id"]), price))
    except (ValueError, AttributeError, KeyError, TypeError):
        raise _unreachable(
            base, f"Otari at {base} sent a model list this could not read. Try again in a moment."
        ) from None
    return served


def _tiered(names: list[str]) -> dict[str, str]:
    tiers = [TIERS[0], TIERS[-1]] if len(names) == 2 else list(TIERS[: len(names)])  # noqa: PLR2004
    return dict(zip(names, tiers, strict=True))


def pick_candidates(served: list[tuple[str, float]], wanted: list[str] | None) -> dict[str, str]:
    """Up to three models to choose among, simplest work first, each with what it is for.

    `wanted` names them in that order; otherwise the cheapest, the middle and the dearest served model.
    """
    if wanted:
        names = wanted
    else:
        ordered = [name for name, _ in sorted(served, key=lambda item: item[1])]
        names = list(dict.fromkeys([ordered[0], ordered[len(ordered) // 2], ordered[-1]])) if ordered else []
    return _tiered(names)


def _model_lines(candidates: dict[str, str]) -> list[str]:
    return [
        f"  {ui.dim(f'{_TASKS.get(use, ""):<{_TASK_WIDTH}}')}  {ui.accent(name)}" for name, use in candidates.items()
    ]


def _refused(probe: Probe, base: str) -> SetupError:
    if probe.status == httpx.codes.BAD_REQUEST and "router" in probe.detail.lower():
        return SetupError(
            f"Otari at {base} has no subagent router switched on, so nothing would answer. "
            f"An operator adds one at {base}/admin/recommender."
        )
    if probe.status == httpx.codes.UNPROCESSABLE_ENTITY:
        return SetupError(f"Otari refused the models to choose among: {probe.detail or 'invalid request'}.")
    if probe.status == httpx.codes.UNAUTHORIZED:
        return SetupError("Otari no longer accepts the stored key. Run otari setup again.")
    return SetupError(f"The subagent router did not answer (HTTP {probe.status}). Nothing was changed.")


def _remaining_ask(cap: dict[str, Any]) -> str:
    """What to suggest for the replacement key: what the old one has left, up to the cent, never below one request."""
    left = float(cap.get("remaining_usd", cap["limit_usd"]))
    cents = max(math.ceil(round(left * 100, 6)), math.ceil(round(MIN_REQUEST_USD * 100, 6)))
    return f"{cents / 100:.2f}"


def _key_that_may_ask(
    client: httpx.Client, base: str, store: KeyStore, key: str, *, open_browser: bool, say: Any
) -> str:
    """The stored key when it may ask the router; otherwise a new one, approved in the browser."""
    try:
        response = client.post(f"{base}{API_ROOT}/routing/recommend", json={}, headers=_auth(key))
    except httpx.HTTPError:
        raise _unreachable(base) from None
    if response.status_code != httpx.codes.FORBIDDEN:
        return key
    say("This key was approved without access to the subagent router, so this asks for one that has it.")
    say()
    issuer = _require_cli_app(client, base)
    try:
        budget = client.get(f"{base}{API_ROOT}/key/budget", headers=_auth(key))
        limits = budget.json().get("limits", []) if budget.status_code == httpx.codes.OK else []
    except httpx.HTTPError:
        raise _unreachable(base) from None
    except (ValueError, AttributeError):
        # The suggested amount is a courtesy: a budget this cannot read just means no suggestion.
        limits = []
    cap = next(
        (item for item in limits if item.get("scope") == "api_token" and item.get("limit_usd") is not None), None
    )
    # What is left, not the old limit: spend so far does not come back with the new key.
    asked = None if cap is None else _remaining_ask(cap)
    issued: dict[str, Any] = {}
    new_key, scopes, manage_url = _approve(
        client,
        base,
        issuer=issuer,
        limit=asked,
        expiration=_ROUTING_KEY_LIFETIME,
        open_browser=open_browser,
        say=say,
        issued=issued,
    )
    if "agents:write" not in scopes:
        raise SetupError(
            "The approved key still has no access to the subagent router. This Otari does not offer it to the CLI."
        )
    store.save(new_key)
    update_manifest(
        expires_at=_expiry_for(_ROUTING_KEY_LIFETIME, issued), **({"manage_url": manage_url} if manage_url else {})
    )
    revoked = _revoke(client, base, key)
    say(f"Approved. The new key ending in {new_key[-4:]} is stored in {store.where}.")
    say("  The old one was revoked." if revoked else "  The old one is still valid: revoke it in the dashboard.")
    claude_router_key(new_key)
    return new_key


# --------------------------------------------------------------------------- Claude Code


def _claude_plugin_installed() -> bool:
    done = _tool(["claude", "plugin", "list", "--json"])
    try:
        listed = json.loads(done.stdout or "[]")
    except ValueError:
        return False
    return any(isinstance(entry, dict) and entry.get("id") == PLUGIN for entry in listed)


def _claude_marketplace_known() -> bool:
    """Whether Claude Code already knew the Otari marketplace before `routing on` added it."""
    done = _tool(["claude", "plugin", "marketplace", "list", "--json"])
    # An answer this cannot read counts as known: keeping a marketplace beats removing one the user relies on.
    if done.returncode != 0:
        return True
    try:
        listed = json.loads(done.stdout or "[]")
    except ValueError:
        return True
    return any(isinstance(entry, dict) and entry.get("name") == MARKETPLACE_NAME for entry in listed)


def _drop_empty_marketplace_list() -> None:
    """Drop the `extraKnownMarketplaces` key Claude Code leaves behind empty after removing the only one."""
    path = claude_user_settings_path()
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return
    if isinstance(settings, dict) and settings.get("extraKnownMarketplaces") == {}:
        del settings["extraKnownMarketplaces"]
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def _claude_on(base: str, key: str, previous: dict[str, Any] | None) -> dict[str, Any]:
    # A plugin or marketplace the user had before routing was on stays when it goes off; a second `on` keeps the
    # first answer.
    preinstalled = previous["preinstalled"] if previous and "preinstalled" in previous else _claude_plugin_installed()
    known = (
        previous["marketplace_preinstalled"]
        if previous and "marketplace_preinstalled" in previous
        else _claude_marketplace_known()
    )
    marketplace = os.environ.get("OTARI_ROUTER_MARKETPLACE") or MARKETPLACE
    done = _tool(["claude", "plugin", "marketplace", "add", marketplace, "--json"])
    if done.returncode != 0:
        raise _fail("Adding the Otari plugin marketplace to Claude Code", done)
    done = _tool(["claude", "plugin", "install", PLUGIN, "--config", f"otari_url={base}", "--json"], stdin="")
    if done.returncode != 0:
        raise _fail("Installing the otari-router plugin", done)
    # Through stdin, never argv: Claude Code keeps it in its secure storage.
    done = _tool(
        ["claude", "plugin", "configure", PLUGIN, "--values-stdin", "--json"],
        stdin=json.dumps({"otari_url": base, "otari_api_key": key}),
    )
    if done.returncode != 0:
        # Nothing is recorded yet, so `routing off` could not find what this left installed.
        if not preinstalled:
            _tool(["claude", "plugin", "uninstall", PLUGIN, "--json"])
        if not known:
            removed = _tool(["claude", "plugin", "marketplace", "remove", MARKETPLACE_NAME, "--json"])
            if removed.returncode == 0:
                _drop_empty_marketplace_list()
        raise _fail("Giving the otari-router plugin its key", done)
    return {"plugin": PLUGIN, "preinstalled": preinstalled, "marketplace_preinstalled": known}


def _claude_off(recorded: dict[str, Any]) -> None:
    if not recorded.get("preinstalled"):
        done = _tool(["claude", "plugin", "uninstall", PLUGIN, "--json"])
        if done.returncode != 0 and "not_installed" not in done.stdout:
            raise _fail("Removing the otari-router plugin", done)
    # A record from before this flag existed says only whether the plugin was the user's; their plugin needs it.
    if not recorded.get("marketplace_preinstalled", recorded.get("preinstalled", False)):
        done = _tool(["claude", "plugin", "marketplace", "remove", MARKETPLACE_NAME, "--json"])
        if done.returncode == 0:
            _drop_empty_marketplace_list()
        elif "not_configured" not in done.stdout:
            raise _fail("Removing the Otari plugin marketplace from Claude Code", done)


# --------------------------------------------------------------------------- pi


def _pi_version() -> tuple[int, ...] | None:
    return _version(_tool(["pi", "--version"]).stdout or "")


def _version(text: str) -> tuple[int, ...] | None:
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", text)
    return tuple(int(part) for part in found.groups()) if found else None


def _pi_otari_version() -> tuple[int, ...] | None:
    package = _pi_dir() / "npm" / "node_modules" / "@mozilla-ai" / "pi-otari" / "package.json"
    return _version(str(_read_json(package).get("version", "")))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError:
        raise SetupError(f"{path} is not valid JSON, so it was left alone. Fix it and run this again.") from None
    return loaded if isinstance(loaded, dict) else {}


def _write_json(path: Path, document: dict[str, Any]) -> None:
    # pi's settings hold no secrets; writing in place keeps the file's own permissions.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _pi_package_listed(extension: str) -> bool:
    """Whether pi's settings list this package, as a string or a `{"source": ...}` entry, pinned or not."""
    try:
        packages = _read_json(_pi_settings()).get("packages", [])
    except SetupError:
        return False
    for package in packages if isinstance(packages, list) else []:
        source = package.get("source") if isinstance(package, dict) else package
        if isinstance(source, str) and (source == extension or source.startswith(f"{extension}@")):
            return True
    return False


def _pi_on(candidates: dict[str, str], previous: dict[str, Any] | None) -> dict[str, Any]:
    version = _pi_version()
    if version is not None and version < PI_MIN_VERSION:
        raise SetupError(f"Subagent routing needs pi 0.99.0 or newer; this is {'.'.join(map(str, version))}.")
    _read_json(_pi_settings())  # a settings file that is not JSON stops here, before anything is installed
    installed = list((previous or {}).get("installed", []))
    for extension in PI_EXTENSIONS:
        if _pi_package_listed(extension):
            continue
        done = _tool(["pi", "install", extension])
        if done.returncode != 0:
            raise _fail(f"Installing {extension} in pi", done)
        installed.append(extension)
    updated = False
    if (found := _pi_otari_version()) is not None and found < PI_OTARI_MIN_VERSION:
        done = _tool(["pi", "update", PI_EXTENSIONS[0]])
        if done.returncode != 0:
            raise _fail("Updating pi-otari", done)
        updated = True
    # pi rewrote its settings for the installs; merge into what is there now.
    settings = _read_json(_pi_settings())
    otari = settings.setdefault("otari", {})
    otari["subagentRouting"] = {"enabled": True, "candidates": candidates}
    _write_json(_pi_settings(), settings)
    return {"installed": installed, "updated_pi_otari": updated, "candidates": candidates}


def _pi_off(recorded: dict[str, Any]) -> None:
    path = _pi_settings()
    settings = _read_json(path)
    otari = settings.get("otari")
    if isinstance(otari, dict) and "subagentRouting" in otari:
        del otari["subagentRouting"]
        if not otari:
            del settings["otari"]
        _write_json(path, settings)
    # Once `otari setup` has configured pi, `otari pi` needs pi-otari, so setup's logout removes it instead.
    setup_owns_pi_otari = isinstance(_read_manifest().get("pi"), dict)
    for extension in recorded.get("installed", []):
        if extension == PI_EXTENSIONS[0] and setup_owns_pi_otari:
            continue
        _tool(["pi", "remove", extension])


# --------------------------------------------------------------------------- commands


def _teardown(tool: str, entry: dict[str, Any], say: Any) -> bool:
    """Undo one tool's routing; a tool that is gone or will not cooperate is a warning, never a stop.

    Returns False only when the tool is there but the teardown failed, so the record is worth keeping.
    """
    if shutil.which(_BINARIES[tool]) is None:
        say(f"{_LABELS[tool]} is not installed, so its routing setup was left as it is.")
        return True
    try:
        if tool == "claude-code":
            _claude_off(entry)
        else:
            _pi_off(entry)
    except (SetupError, OSError) as error:
        say(f"Could not fully remove routing from {_LABELS[tool]}: {error}")
        return False
    return True


def routing_off_all(say: Any) -> list[str]:
    """Undo every `routing on`; what `otari logout` calls. Returns the tools it was on for."""
    recorded = _read_manifest().get("routing") or {}
    for tool, entry in recorded.items():
        _teardown(tool, entry, say)
    if recorded:
        update_manifest(routing=None)
        say(f"Subagent routing is off in {', '.join(_LABELS.get(tool, tool) for tool in recorded)}.")
    return list(recorded)


def _selected(tools: tuple[str, ...]) -> list[str]:
    chosen = list(tools) or [tool for tool in TOOL_IDS if shutil.which(_BINARIES[tool])]
    missing = [tool for tool in chosen if shutil.which(_BINARIES[tool]) is None]
    if missing:
        raise SetupError(f"{_LABELS[missing[0]]} is not installed: no `{_BINARIES[missing[0]]}` command was found.")
    if not chosen:
        raise SetupError("Neither Claude Code nor pi is installed, so there is nothing to route.")
    return chosen


@click.group("routing")
def routing() -> None:
    """Let Otari pick the model each new subagent starts on, in Claude Code and pi."""


@routing.command("on")
@click.option(
    "--tool",
    "tools",
    multiple=True,
    type=click.Choice(TOOL_IDS),
    help="Only this tool. Repeat for both. Default: each of Claude Code and pi installed here.",
)
@click.option(
    "--models",
    help=(
        "For pi: the models for simple, moderate and hard tasks, in that order, comma-separated. Two models "
        "are for simple and hard tasks. Default: the cheapest, a middle and the dearest model your workspace serves."
    ),
)
@click.option("--url", help="The Otari API address. Default: the one `otari setup` used.")
@click.option("--no-browser", is_flag=True, help="Print the approval link without opening it, if a new key is needed.")
@click.option("--json", "as_json", is_flag=True, help="Print one JSON object when done. It never contains the key.")
def routing_on(tools: tuple[str, ...], models: str | None, url: str | None, no_browser: bool, as_json: bool) -> None:
    """Turn subagent routing on.

    Asks Otari for one recommendation first, so nothing is installed when no router would answer. In Claude
    Code it installs the otari-router plugin for every session, plain `claude` included. In pi it installs
    pi-otari and pi-subagents if missing and names the models to choose among in pi's settings. Each pick
    is one decision call billed to this machine's Otari key.
    """

    def say(text: str = "") -> None:
        click.echo(text, err=as_json)

    base = _resolve_url(url)
    store = KeyStore(base)
    key = store.load()
    if key is None:
        raise SetupError("Not set up. Run otari setup first.")
    chosen = _selected(tools)
    # A model named twice is one candidate, so `a,a` is too few and `a,b,a` is two.
    wanted = list(dict.fromkeys(name.strip() for name in models.split(",") if name.strip())) if models else None
    if wanted is not None and not 2 <= len(wanted) <= len(TIERS):  # noqa: PLR2004
        raise click.BadParameter(
            "Name two models (simple, hard) or three (simple, moderate, hard).", param_hint="--models"
        )
    try:
        results: dict[str, Any] = {}
        with httpx.Client(timeout=30, follow_redirects=False) as client:
            key = _key_that_may_ask(client, base, store, key, open_browser=not no_browser, say=say)
            recorded = dict(_read_manifest().get("routing") or {})
            # Printed once every tool is on, so a failure part way never follows a line saying it worked.
            lines: list[str] = []
            for tool in chosen:
                candidates = None
                if tool == "pi":
                    candidates = pick_candidates(_served(client, base, key), wanted)
                    if len(candidates) < 2:  # noqa: PLR2004
                        raise SetupError(
                            "pi needs at least two models to choose among, and your workspace serves fewer."
                        )
                probe = _probe(client, base, key, tool, candidates)
                if probe.status != httpx.codes.OK:
                    raise _refused(probe, base)
                recorded[tool] = (
                    _claude_on(base, key, recorded.get(tool))
                    if tool == "claude-code"
                    else _pi_on(candidates or {}, recorded.get(tool))
                )
                update_manifest(routing=recorded)
                results[tool] = {"check_pick": probe.model, "candidates": candidates}
                lines.append("")
                if tool == "claude-code":
                    names = list(probe.probabilities or CLAUDE_MODELS)
                    lines.append(ui.heading("Claude Code"))
                    lines += _model_lines(_tiered(names) if len(names) <= len(TIERS) else dict.fromkeys(names, ""))
                else:
                    lines.append(ui.heading("pi") + ui.dim("  start it with ") + ui.command("otari pi"))
                    lines += _model_lines(candidates or {})
            footer = [("Turn off", "otari routing off")]
            if pi := results.get("pi"):
                footer.insert(
                    0, ("Change pi's models", f"otari routing on --tool pi --models {','.join(pi['candidates'])}")
                )
            width = max(len(label) for label, _ in footer)
            say(ui.done(ui.heading("Subagent routing is on")))
            for line in lines:
                say(line)
            say()
            for label, command in footer:
                say(f"{ui.dim(f'{label:<{width}}')}  {ui.command(command)}")
            say(ui.dim("Each pick is one small call billed to your Otari key."))
        if as_json:
            click.echo(json.dumps({"status": "ok", "url": base, "routing": results}))
    except SetupError as error:
        if error.reason != "unreachable":
            raise
        error.show()
        raise click.exceptions.Exit(EXIT_UNREACHABLE) from None


@routing.command("off")
@click.option("--tool", "tools", multiple=True, type=click.Choice(TOOL_IDS), help="Only this tool. Default: all.")
def routing_off(tools: tuple[str, ...]) -> None:
    """Turn subagent routing off and remove what `otari routing on` added."""
    recorded = dict(_read_manifest().get("routing") or {})
    targets = [tool for tool in (tools or tuple(recorded)) if tool in recorded]
    if not targets:
        click.echo("Subagent routing is not on.")
        return
    cleared: list[str] = []
    for tool in targets:
        if _teardown(tool, recorded[tool], click.echo):
            del recorded[tool]
            cleared.append(tool)
    update_manifest(routing=recorded or None)
    if cleared:
        click.echo(f"Subagent routing is off in {', '.join(_LABELS[tool] for tool in cleared)}.")
