"""What `routing on` adds is recorded in Otari's setup file, so `routing off` and `otari logout`
remove exactly that.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from typing import Any

import click
import httpx

from otari_agent import ui
from otari_agent._approval import approve_key, require_cli_app, revoke_key, state_lock
from otari_agent._common import (
    API_ROOT,
    EXIT_UNREACHABLE,
    KEY_REFRESH_NOTICE,
    MIN_REQUEST_USD,
    KeyStore,
    SetupError,
    auth_headers,
    claude_router_key,
    expiry_for,
    lists_limits,
    may_answer_later,
    own_cap,
    read_manifest,
    resolve_url,
    rotate_key,
    unreachable_error,
    update_manifest,
)
from otari_agent._pi_tools import (
    PI_MIN_VERSION,
    PI_OTARI_MIN_VERSION,
    PI_OTARI_SOURCE,
    pi_otari_version,
    pi_package_listed,
    pi_settings_path,
    pi_version,
    read_json_dict,
    run_tool,
    tool_error,
    write_json_dict,
)
from otari_agent.claude_code_paths import claude_user_settings_path

_ROUTING_KEY_LIFETIME = "30-days"
PLUGIN = "otari-router@otari"
MARKETPLACE = "mozilla-ai/otari"
MARKETPLACE_NAME = PLUGIN.split("@", 1)[1]
PI_EXTENSIONS = (PI_OTARI_SOURCE, "npm:pi-subagents")
TIERS = (
    "Simple, mechanical work: find, search, read and report.",
    "Moderate reasoning: contained code changes, tests.",
    "Hard reasoning: design choices, subtle bugs, large refactors.",
)
_TASKS = {TIERS[0]: "simple", TIERS[1]: "moderate", TIERS[2]: "hard"}
_TASK_WIDTH = max(map(len, _TASKS.values()))
CLAUDE_MODELS = ("haiku", "sonnet", "opus")
PROBE_TASK = "Find where the config file is read and report the function names."
TOOL_IDS = ("claude-code", "pi")
_LABELS = {"claude-code": "Claude Code", "pi": "pi"}
_BINARIES = {"claude-code": "claude", "pi": "pi"}

_run = subprocess.run


@dataclass(frozen=True)
class Probe:
    status: int
    model: str | None = None
    detail: str = ""
    probabilities: dict[str, float] | None = None


def _tool(argv: list[str], *, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return run_tool(argv, stdin=stdin, runner=_run)


def _probe(client: httpx.Client, base: str, key: str, tool: str, candidates: dict[str, str] | None) -> Probe:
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
        response = client.post(f"{base}{API_ROOT}/routing/recommend", json=body, headers=auth_headers(key), timeout=30)
    except httpx.HTTPError:
        raise unreachable_error(base) from None
    try:
        answer = response.json()
    except ValueError:
        answer = {}
    detail = answer.get("detail") if isinstance(answer, dict) else None
    model = answer.get("model") if isinstance(answer, dict) else None
    # Its keys are the models the router chose among, which an operator may have changed from the
    # defaults.
    odds = answer.get("probabilities") if isinstance(answer, dict) else None
    return Probe(
        response.status_code,
        model if isinstance(model, str) else None,
        str(detail or ""),
        odds if isinstance(odds, dict) and odds else None,
    )


def _served(client: httpx.Client, base: str, key: str) -> list[tuple[str, float]]:
    try:
        response = client.get(f"{base}{API_ROOT}/models", headers=auth_headers(key))
    except httpx.HTTPError:
        raise unreachable_error(base) from None
    if response.status_code == httpx.codes.UNAUTHORIZED:
        raise SetupError("Otari no longer accepts the stored key. Run otari setup again.")
    if response.status_code != httpx.codes.OK:
        raise unreachable_error(base, f"Otari at {base} answered HTTP {response.status_code}. Try again in a moment.")
    served = []
    try:
        for model in response.json().get("data", []):
            pricing = model.get("pricing") or {}
            price = float(pricing.get("input_price_per_million") or 0) + float(
                pricing.get("output_price_per_million") or 0
            )
            served.append((str(model["id"]), price))
    except (ValueError, AttributeError, KeyError, TypeError):
        raise unreachable_error(
            base, f"Otari at {base} sent a model list this could not read. Try again in a moment."
        ) from None
    return served


def _tiered(names: list[str]) -> dict[str, str]:
    tiers = [TIERS[0], TIERS[-1]] if len(names) == 2 else list(TIERS[: len(names)])  # noqa: PLR2004
    return dict(zip(names, tiers, strict=True))


def pick_candidates(served: list[tuple[str, float]], wanted: list[str] | None) -> dict[str, str]:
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
    left = float(cap.get("remaining_usd", cap["limit_usd"]))
    cents = max(math.ceil(round(left * 100, 6)), math.ceil(round(MIN_REQUEST_USD * 100, 6)))
    return f"{cents / 100:.2f}"


def _own_limit(client: httpx.Client, base: str, key: str, say: Any) -> dict[str, Any] | None:
    """Raises on a read that failed for now: asking without the limit would replace a capped key
    with one that has none.
    """
    try:
        response = client.get(f"{base}{API_ROOT}/key/budget", headers=auth_headers(key))
    except httpx.HTTPError:
        raise unreachable_error(base) from None
    if response.status_code == httpx.codes.OK:
        body = None
        with contextlib.suppress(ValueError):
            body = response.json()
        if not lists_limits(body):
            raise unreachable_error(
                base, f"Otari at {base} gave an answer this cannot read for this key's spending limit. Nothing changed."
            )
        return own_cap(body)
    if may_answer_later(response.status_code):
        raise unreachable_error(
            base,
            f"Otari at {base} answered HTTP {response.status_code} for this key's spending limit. "
            "Nothing changed. Try again in a moment.",
        )
    say("This key cannot read its own spending limit, so the new one starts without one. Set it on the approval page.")
    return None


def _key_that_may_ask(
    client: httpx.Client, base: str, store: KeyStore, key: str, *, open_browser: bool, say: Any
) -> str:
    try:
        response = client.post(f"{base}{API_ROOT}/routing/recommend", json={}, headers=auth_headers(key))
    except httpx.HTTPError:
        raise unreachable_error(base) from None
    if response.status_code != httpx.codes.FORBIDDEN:
        return key
    issuer = require_cli_app(client, base)
    say("This key was approved without access to the subagent router, so this asks for one that has it.")
    cap = _own_limit(client, base, key, say)
    say()
    # What is left, not the old limit: spend so far does not come back with the new key.
    asked = None if cap is None else _remaining_ask(cap)
    issued: dict[str, Any] = {}
    new_key, scopes, manage_url = approve_key(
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
        # This key is stored nowhere, so logout could not revoke it later.
        left = "" if revoke_key(client, base, new_key) else f" Revoke the unused key at {manage_url or f'{base}/keys'}."
        raise SetupError(
            "The approved key still has no access to the subagent router. This Otari does not offer it to the CLI."
            + left
        )
    with state_lock():
        rotate_key(store, key, new_key, expires_at=expiry_for(_ROUTING_KEY_LIFETIME, issued), manage_url=manage_url)
    revoked = revoke_key(client, base, key)
    say(f"Approved. The new key ending in {new_key[-4:]} is stored in {store.where}.")
    say("  The old one was revoked." if revoked else "  The old one is still valid: revoke it in the dashboard.")
    say(KEY_REFRESH_NOTICE)
    claude_router_key(new_key)
    return new_key


def _claude_plugin_installed() -> bool:
    done = _tool(["claude", "plugin", "list", "--json"])
    # An answer this cannot read counts as installed: keeping a plugin beats removing the user's own.
    if done.returncode != 0:
        return True
    try:
        listed = json.loads(done.stdout or "[]")
    except ValueError:
        return True
    return any(isinstance(entry, dict) and entry.get("id") == PLUGIN for entry in listed)


def _claude_marketplace_known() -> bool:
    done = _tool(["claude", "plugin", "marketplace", "list", "--json"])
    # An answer this cannot read counts as known: keeping a marketplace beats removing one the user
    # relies on.
    if done.returncode != 0:
        return True
    try:
        listed = json.loads(done.stdout or "[]")
    except ValueError:
        return True
    return any(isinstance(entry, dict) and entry.get("name") == MARKETPLACE_NAME for entry in listed)


def _drop_empty_marketplace_list() -> None:
    """Claude Code leaves an empty `extraKnownMarketplaces` key behind after removing the only
    marketplace.
    """
    path = claude_user_settings_path()
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return
    if isinstance(settings, dict) and settings.get("extraKnownMarketplaces") == {}:
        del settings["extraKnownMarketplaces"]
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def _claude_on(base: str, key: str, previous: dict[str, Any] | None) -> dict[str, Any]:
    # A plugin or marketplace the user had before routing stays when it goes off; a second `on`
    # keeps the first answer.
    preinstalled = previous["preinstalled"] if previous and "preinstalled" in previous else _claude_plugin_installed()
    known = (
        previous["marketplace_preinstalled"]
        if previous and "marketplace_preinstalled" in previous
        else _claude_marketplace_known()
    )
    marketplace = os.environ.get("OTARI_ROUTER_MARKETPLACE") or MARKETPLACE
    done = _tool(["claude", "plugin", "marketplace", "add", marketplace, "--json"])
    if done.returncode != 0:
        raise tool_error("Adding the Otari plugin marketplace to Claude Code", done)
    done = _tool(["claude", "plugin", "install", PLUGIN, "--config", f"otari_url={base}", "--json"], stdin="")
    if done.returncode != 0:
        raise tool_error("Installing the otari-router plugin", done)
    # Through stdin, never argv: Claude Code keeps it in its secure storage.
    done = _tool(
        ["claude", "plugin", "configure", PLUGIN, "--values-stdin", "--json"],
        stdin=json.dumps({"otari_url": base, "otari_api_key": key}),
    )
    if done.returncode != 0:
        # On a second `on` the plugin was already working, so it stays.
        if previous is None and not preinstalled:
            _tool(["claude", "plugin", "uninstall", PLUGIN, "--json"])
        if previous is None and not known:
            removed = _tool(["claude", "plugin", "marketplace", "remove", MARKETPLACE_NAME, "--json"])
            if removed.returncode == 0:
                _drop_empty_marketplace_list()
        raise tool_error("Giving the otari-router plugin its key", done)
    return {"plugin": PLUGIN, "preinstalled": preinstalled, "marketplace_preinstalled": known}


def _claude_off(recorded: dict[str, Any]) -> None:
    if not recorded.get("preinstalled"):
        done = _tool(["claude", "plugin", "uninstall", PLUGIN, "--json"])
        if done.returncode != 0 and "not_installed" not in done.stdout:
            raise tool_error("Removing the otari-router plugin", done)
    # A record from before this flag existed says only whether the plugin was the user's; their
    # plugin needs the marketplace.
    if not recorded.get("marketplace_preinstalled", recorded.get("preinstalled", False)):
        done = _tool(["claude", "plugin", "marketplace", "remove", MARKETPLACE_NAME, "--json"])
        if done.returncode == 0:
            _drop_empty_marketplace_list()
        elif "not_configured" not in done.stdout:
            raise tool_error("Removing the Otari plugin marketplace from Claude Code", done)


def _pi_on(candidates: dict[str, str], previous: dict[str, Any] | None) -> dict[str, Any]:
    version = pi_version(runner=_run)
    if version is not None and version < PI_MIN_VERSION:
        raise SetupError(f"Subagent routing needs pi 0.99.0 or newer; this is {'.'.join(map(str, version))}.")
    read_json_dict(pi_settings_path())
    installed = list((previous or {}).get("installed", []))
    added: list[str] = []
    try:
        for extension in PI_EXTENSIONS:
            if pi_package_listed(extension):
                continue
            done = _tool(["pi", "install", extension])
            if done.returncode != 0:
                raise tool_error(f"Installing {extension} in pi", done)
            installed.append(extension)
            added.append(extension)
        updated = False
        if (found := pi_otari_version()) is not None and found < PI_OTARI_MIN_VERSION:
            done = _tool(["pi", "update", PI_EXTENSIONS[0]])
            if done.returncode != 0:
                raise tool_error("Updating pi-otari", done)
            updated = True
        # pi rewrote its settings for the installs; merge into what is there now.
        settings = read_json_dict(pi_settings_path())
        otari = settings.setdefault("otari", {})
        otari["subagentRouting"] = {"enabled": True, "candidates": candidates}
        write_json_dict(pi_settings_path(), settings)
    except (SetupError, OSError):
        # Nothing is recorded until this returns, and a later `on` skips what is already listed.
        for extension in added:
            if _tool(["pi", "remove", extension]).returncode != 0:
                click.echo(f"Could not remove {extension} from pi. Run: pi remove {extension}", err=True)
        raise
    return {"installed": installed, "updated_pi_otari": updated, "candidates": candidates}


def _pi_off(recorded: dict[str, Any]) -> None:
    path = pi_settings_path()
    settings = read_json_dict(path)
    otari = settings.get("otari")
    if isinstance(otari, dict) and "subagentRouting" in otari:
        del otari["subagentRouting"]
        if not otari:
            del settings["otari"]
        write_json_dict(path, settings)
    # Once `otari setup` has configured pi, `otari pi` needs pi-otari, so setup's logout removes it instead.
    setup_owns_pi_otari = isinstance(read_manifest().get("pi"), dict)
    failed: SetupError | None = None
    for extension in recorded.get("installed", []):
        if extension == PI_EXTENSIONS[0] and setup_owns_pi_otari:
            continue
        done = _tool(["pi", "remove", extension])
        # pi also refuses to remove a package that is already gone.
        if done.returncode != 0 and pi_package_listed(extension):
            failed = failed or tool_error(f"Removing {extension} from pi", done)
    if failed is not None:
        raise failed


def _teardown(tool: str, entry: dict[str, Any], say: Any) -> bool:
    """Returns False only when the tool is there but the teardown failed, so the record is worth
    keeping.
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


def _removal_commands(tool: str, entry: dict[str, Any]) -> list[str]:
    if tool == "pi":
        installed = entry.get("installed", [])
        try:
            read_json_dict(pi_settings_path())
        except (SetupError, OSError):
            left = installed
        else:
            left = [extension for extension in installed if pi_package_listed(extension)]
        return [f"pi remove {extension}" for extension in left]
    try:
        plugin, marketplace = _claude_plugin_installed(), _claude_marketplace_known()
    except (SetupError, OSError):
        plugin = marketplace = True
    commands = []
    if plugin and not entry.get("preinstalled"):
        commands.append(f"claude plugin uninstall {PLUGIN}")
    if marketplace and not entry.get("marketplace_preinstalled", entry.get("preinstalled", False)):
        commands.append(f"claude plugin marketplace remove {MARKETPLACE_NAME}")
    return commands


def routing_off_all(say: Any) -> list[str]:
    recorded = read_manifest().get("routing") or {}
    off: list[str] = []
    for tool, entry in recorded.items():
        if not _teardown(tool, entry, say):
            # Logout deletes the record, so `otari routing off` could not retry this later.
            for command in _removal_commands(tool, entry):
                say(f"  Finish it with: {command}")
            continue
        if shutil.which(_BINARIES[tool]) is not None:
            off.append(_LABELS.get(tool, tool))
    if recorded:
        with state_lock():
            update_manifest(routing=None)
        if off:
            say(f"Subagent routing is off in {', '.join(off)}.")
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

    base = resolve_url(url)
    store = KeyStore(base)
    key = store.load()
    if key is None:
        raise SetupError("Not set up. Run otari setup first.")
    chosen = _selected(tools)
    wanted = list(dict.fromkeys(name.strip() for name in models.split(",") if name.strip())) if models else None
    if wanted is not None and not 2 <= len(wanted) <= len(TIERS):  # noqa: PLR2004
        raise click.BadParameter(
            "Name two models (simple, hard) or three (simple, moderate, hard).", param_hint="--models"
        )
    try:
        results: dict[str, Any] = {}
        with httpx.Client(timeout=30, follow_redirects=False) as client:
            key = _key_that_may_ask(client, base, store, key, open_browser=not no_browser, say=say)
            recorded = dict(read_manifest().get("routing") or {})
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
                with state_lock():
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
    recorded = dict(read_manifest().get("routing") or {})
    targets = [tool for tool in (tools or tuple(recorded)) if tool in recorded]
    if not targets:
        click.echo("Subagent routing is not on.")
        return
    cleared: list[str] = []
    for tool in targets:
        if _teardown(tool, recorded[tool], click.echo):
            del recorded[tool]
            if shutil.which(_BINARIES[tool]) is not None:
                cleared.append(tool)
    with state_lock():
        update_manifest(routing=recorded or None)
    if cleared:
        click.echo(f"Subagent routing is off in {', '.join(_LABELS[tool] for tool in cleared)}.")
