from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

import click

from otari_agent._common import otari_binary_path as _otari_binary_path
from otari_agent._pi_tools import (
    PI_OTARI_MIN_GUARDRAILS_VERSION,
    PI_OTARI_PACKAGE,
    PI_OTARI_SOURCE,
    PiExtensionInstall,
    pi_user_extension,
)
from otari_agent.claude_code_paths import claude_user_settings_path
from otari_agent.domain.types import CommandGate, PathGate, PolicySpec
from otari_agent.hook import (
    _GIT_LOCATION_VARS,
    GUARDRAIL_DIR,
    GUARDRAIL_FILE,
    GuardrailOrigin,
    _guardrail_moved_notice,
    _hook_discover_guardrail_files,
    _hook_find_repo_root,
    _hook_guardrail_spec,
    _hook_judge_workdir,
)


def _policy_checks_reads(spec: PolicySpec) -> bool:
    return any(isinstance(gate, PathGate) and "pre_tool_use.read_target" in gate.runs for gate in spec.gates)


class _MatcherNeeds(NamedTuple):
    bash: bool
    read: bool


def _guardrail_matcher_needs(spec: PolicySpec | None) -> _MatcherNeeds:
    """`bash` ignores gate `runs`: no path-gate source is collectable from a Bash call, so only a
    command gate uses that matcher.
    """
    if spec is None:
        return _MatcherNeeds(bash=False, read=False)
    return _MatcherNeeds(
        bash=any(isinstance(gate, CommandGate) for gate in spec.gates),
        read=_policy_checks_reads(spec),
    )


def _policy_header(repo_name: str) -> str:
    """The id is quoted because a directory name containing ": " or starting with `*`, `&` or `@` is
    not a bare YAML scalar.
    """
    return (
        'schema_version: "1.0"\n'
        "policy:\n"
        f"  id: {json.dumps(f'{repo_name}/guardrails')}\n"
        "  description: Rules this repo checks on its own working tree.\n"
        "\n"
        "gates:\n"
    )


def _starter_gates_yaml(repo_name: str) -> str:
    """A read gate alone makes `otari guardrails validate` warn, so the starter ships it with the
    command gate that covers shell reads.
    """
    return _policy_header(repo_name) + (
        "  - id: no-force-push\n"
        "    type: command\n"
        "    runs: [pre_tool_use.command]\n"
        "    enforcement: advisory\n"
        '    forbidden: ["git push --force"]\n'
        "    message: >-\n"
        "      Force-pushing rewrites shared history. Use --force-with-lease\n"
        "      if you must.\n"
        "\n"
        "  - id: no-committed-env-file\n"
        "    type: path\n"
        # A path nothing legitimately generates: a gate over a generated file warns on the very
        # command that regenerates it.
        "    runs: [pre_tool_use.edit_target, stop.working_tree]\n"
        "    enforcement: advisory\n"
        '    forbidden: [".env", "**/.env"]\n'
        "    message: >-\n"
        "      A .env file holds secrets and does not belong in the repo.\n"
        "      Keep it untracked and out of commits.\n"
        "\n"
        "  - id: no-reading-env-file\n"
        "    type: path\n"
        "    runs: [pre_tool_use.read_target]\n"
        "    enforcement: advisory\n"
        '    forbidden: [".env", "**/.env"]\n'
        "    message: >-\n"
        "      A .env file holds secrets. Do not read one.\n"
        "\n"
        "  - id: no-shell-access-to-env-file\n"
        "    type: command\n"
        # A read gate misses shell reads and nothing catches them afterwards, so the shell side
        # needs its own command gate.
        "    runs: [pre_tool_use.command]\n"
        "    enforcement: advisory\n"
        "    accept_warnings: [single-token-phrase]\n"
        '    forbidden: [".env", "**/.env"]\n'
        "    message: >-\n"
        "      A .env file holds secrets. Do not name one in a shell command:\n"
        "      a shell read is invisible to the read gate and can print the\n"
        "      value into the transcript.\n"
    )


def _otari_hook_argv(command: str) -> list[str] | None:
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    if len(argv) >= 2 and Path(argv[0]).stem == "otari" and argv[1] == "hook":
        return argv
    return None


def _merge_hook_entry(settings_path: Path, event: str, command: str, *, matcher: str | None = None) -> bool:
    """Every otari hook item in the event is rewritten, since Claude Code runs every matching entry;
    `Stop` entries carry no `matcher`.
    """
    if settings_path.is_file():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise click.ClickException(f"{settings_path} is not valid UTF-8: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise click.ClickException(f"{settings_path} is not valid JSON: {exc}") from exc
        if not isinstance(settings, dict):
            raise click.ClickException(f"{settings_path} must contain a JSON object at the top level.")
    else:
        settings = {}

    hooks_section = settings.setdefault("hooks", {})
    if not isinstance(hooks_section, dict):
        raise click.ClickException(f'{settings_path}\'s "hooks" must be a JSON object.')
    entries = hooks_section.setdefault(event, [])
    if not isinstance(entries, list):
        raise click.ClickException(f'{settings_path}\'s "hooks.{event}" must be a JSON array.')

    def entry_for(hook_item: dict[str, object]) -> dict[str, object]:
        new_entry: dict[str, object] = {"hooks": [hook_item]}
        return {"matcher": matcher, **new_entry} if matcher is not None else new_entry

    updated = False
    split_items: list[dict[str, object]] = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("hooks"), list):
            continue
        # Reversed, because splitting pops the item this index names.
        for index in reversed(range(len(entry["hooks"]))):
            hook_item = entry["hooks"][index]
            existing_command = hook_item.get("command") if isinstance(hook_item, dict) else None
            if not isinstance(existing_command, str) or _otari_hook_argv(existing_command) is None:
                continue
            if matcher is not None and len(entry["hooks"]) > 1:
                split_item = entry["hooks"].pop(index)
                split_item["command"] = command
                split_items.append(split_item)
            else:
                if matcher is not None:
                    entry["matcher"] = matcher
                hook_item["command"] = command
            updated = True

    entries.extend(entry_for(item) for item in split_items)
    if not updated:
        entries.append(entry_for({"type": "command", "command": command}))

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return not updated


def _refuse_write_outside_repo(root: Path, path: Path) -> None:
    """A repository can ship the settings file or a parent directory as a symlink, so a write could
    land in the user's own `~/.claude/settings.json`.
    """
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise click.ClickException(
            f"{path.relative_to(root)} resolves to {resolved}, outside this repository, so it was not written."
        )


_HOOK_GIT_TIMEOUT_SECONDS = 10


def _hook_git(root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    """Inside a Git hook, exported `GIT_DIR`, `GIT_WORK_TREE` and `GIT_INDEX_FILE` override `cwd`,
    so they are dropped.
    """
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_VARS}
    try:
        return subprocess.run(  # noqa: S603 - fixed program, no shell, explicit cwd
            ["git", *args],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_HOOK_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None


def _git_last_exclude_line(existing: bytes) -> bytes:
    """Git ends a line at LF only, keeps leading spaces and drops one trailing CR; `splitlines` and
    `strip` disagree on all three.
    """
    for line in reversed(existing.split(b"\n")):
        if line:
            return line[:-1] if line.endswith(b"\r") else line
    return b""


def _hook_exclude_settings_file(root: Path, settings_path: Path) -> str | None:
    """The setup file names an absolute binary path, so committing it breaks teammates' hooks;
    `.git/info/exclude` is never committed.
    """
    # `root` is the first ancestor holding `.git`, not necessarily Git's top level, which repo-
    # relative paths need.
    top = _hook_git(root, "rev-parse", "--show-toplevel")
    top_level = top.stdout.strip() if top is not None and top.returncode == 0 else ""
    if not top_level or Path(top_level).resolve() != root.resolve():
        return None
    relative = settings_path.relative_to(root).as_posix()
    ignored = _hook_git(root, "check-ignore", "--quiet", "--", relative)
    # 1 is Git's "no ignore rule covers this"; 0 means one already does, and
    # anything else means Git could not answer (no repository, no git binary).
    if ignored is None or ignored.returncode != 1:
        return None
    # An exclude rule does nothing to a file already in the index, and `--error-unmatch` answers for
    # a staged file too.
    tracked = _hook_git(root, "ls-files", "--error-unmatch", "--", relative)
    if tracked is not None and tracked.returncode == 0:
        return (
            f"{relative} is tracked by Git, so the machine-specific path in it will be committed. "
            f"Run 'git rm --cached {relative}' to keep it per machine."
        )
    # Not `root / ".git"`: a worktree or submodule keeps that path elsewhere.
    located = _hook_git(root, "rev-parse", "--git-path", "info/exclude")
    if located is None or located.returncode != 0 or not located.stdout.strip():
        return None
    exclude_path = Path(located.stdout.strip())
    if not exclude_path.is_absolute():
        exclude_path = root / exclude_path
    try:
        # Raw bytes: `read_text` turns a lone trailing CR into a newline, which would join the rule
        # to the line above it.
        existing = exclude_path.read_bytes() if exclude_path.is_file() else b""
        # The rule is already last, so a later negation undid it; appending another copy would not
        # change that.
        if _git_last_exclude_line(existing) != relative.encode():
            exclude_path.parent.mkdir(parents=True, exist_ok=True)
            separator = b"" if not existing or existing.endswith(b"\n") else b"\n"
            with exclude_path.open("ab") as handle:
                handle.write(separator + f"{relative}\n".encode())
    except OSError:
        return None
    # A negation in `.gitignore` outranks the exclude file in any order, so only asking Git says
    # whether the file is ignored.
    verified = _hook_git(root, "check-ignore", "--quiet", "--", relative)
    if verified is None:
        return f"Could not confirm that Git now ignores {relative}, so check {exclude_path} by hand."
    if verified.returncode != 0:
        return (
            f"{relative} is still visible to Git, so the machine-specific path in it is committable: "
            f"a negated rule ('!{relative}') in a .gitignore file overrides {exclude_path}. "
            "Remove that rule to let the exclude file keep the file out."
        )
    return f"Added {relative} to {exclude_path}, so the machine-specific path in it stays out of Git."


class _HookSetup(NamedTuple):
    """Codex docs say "exec" aliases "code_mode_exec" but that is unconfirmed, so `command_matcher`
    names both literally.
    """

    settings_dir: str
    settings_name: str
    edit_matcher: str
    command_matcher: str
    read_matcher: str | None


_HOOK_SETUP_BY_HARNESS = {
    "claude-code": _HookSetup(".claude", "settings.local.json", "Edit|Write|NotebookEdit", "Bash", "Read"),
    # Codex has no read tool to match: its reads go through the shell, so a read gate is not
    # collectable there.
    "codex": _HookSetup(".codex", "hooks.json", "apply_patch", "Bash|exec|code_mode_exec", None),
}


def _registered_otari_hook_argvs(settings_path: Path, event: str | None = None) -> list[list[str]]:
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    hooks_section = settings.get("hooks") if isinstance(settings, dict) else None
    if not isinstance(hooks_section, dict):
        return []
    argvs = []
    for name, entries in hooks_section.items():
        if event is not None and name != event:
            continue
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("hooks"), list):
                continue
            for hook_item in entry["hooks"]:
                command = hook_item.get("command") if isinstance(hook_item, dict) else None
                argv = _otari_hook_argv(command) if isinstance(command, str) else None
                if argv is not None:
                    argvs.append(argv)
    return argvs


def _hook_global_registration_without_repo_only() -> Path | None:
    """That registration runs in every repository, so it would still enforce the person's gates
    where the repo's own entry turned them off.
    """
    settings_path = claude_user_settings_path()
    if any("--repo-only" not in argv for argv in _registered_otari_hook_argvs(settings_path)):
        return settings_path
    return None


_PI_COMMAND_TIMEOUT_SECONDS = 300


def _hook_run_pi(pi_path: str, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # noqa: S603 - fixed argv, no shell, resolved executable path
            [pi_path, *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_PI_COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise click.ClickException(
            f"pi {' '.join(args)} did not finish within {_PI_COMMAND_TIMEOUT_SECONDS}s."
        ) from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"Could not run pi {' '.join(args)}: {exc}") from exc


def _hook_setup_pi_install(pi_path: str) -> None:
    if click.confirm(f"Install {PI_OTARI_PACKAGE} into pi (pi install {PI_OTARI_SOURCE})?", default=True):
        installed = _hook_run_pi(pi_path, "install", PI_OTARI_SOURCE, cwd=_hook_judge_workdir())
        output = (installed.stdout + installed.stderr).strip()
        if output:
            click.echo(output)
        if installed.returncode != 0:
            raise click.ClickException(f"pi install {PI_OTARI_SOURCE} exited {installed.returncode}.")
        click.echo(f"Installed {PI_OTARI_PACKAGE}.")
    else:
        click.echo(f"Skipping. Run `pi install {PI_OTARI_SOURCE}` to enable Agent Guardrails in pi.")


def _hook_setup_pi_upgrade(pi_path: str, current: PiExtensionInstall) -> None:
    minimum = ".".join(map(str, PI_OTARI_MIN_GUARDRAILS_VERSION))
    found = ".".join(map(str, current.version or ()))
    if current.source != PI_OTARI_SOURCE:
        raise click.ClickException(
            f"{current.source} is pinned to {found}, older than {minimum}, the first release that enforces "
            f"Agent Guardrails correctly. Run `pi remove {current.source}` and `pi install {PI_OTARI_SOURCE}`, "
            "then re-run `otari hook setup --harness pi`."
        )
    if not click.confirm(
        f"{PI_OTARI_PACKAGE} {found} is installed, but Agent Guardrails need {minimum} or later. "
        f"Update it (pi update {PI_OTARI_SOURCE})?",
        default=True,
    ):
        click.echo(f"Skipping. pi's guardrails stay incomplete until `pi update {PI_OTARI_SOURCE}` is run.")
        return
    updated = _hook_run_pi(pi_path, "update", PI_OTARI_SOURCE, cwd=_hook_judge_workdir())
    output = (updated.stdout + updated.stderr).strip()
    if output:
        click.echo(output)
    if updated.returncode != 0:
        raise click.ClickException(f"pi update {PI_OTARI_SOURCE} exited {updated.returncode}.")
    click.echo(f"Updated {PI_OTARI_PACKAGE}.")


def _hook_setup_pi() -> None:
    """`pi list` runs from `_hook_judge_workdir()` so a package installed only for the current
    project is not mistaken for a user-wide one.
    """
    pi_path = shutil.which("pi")
    if pi_path is None:
        click.echo(
            "pi was not found on PATH. Install pi, then run:\n\n"
            f"    pi install {PI_OTARI_SOURCE}\n\n"
            "and re-run `otari hook setup --harness pi`."
        )
        return

    listing = _hook_run_pi(pi_path, "list", cwd=_hook_judge_workdir())
    current = pi_user_extension(listing.stdout) if listing.returncode == 0 else None
    if current is None:
        _hook_setup_pi_install(pi_path)
    elif current.version is not None and current.version < PI_OTARI_MIN_GUARDRAILS_VERSION:
        _hook_setup_pi_upgrade(pi_path, current)
    else:
        click.echo(f"{PI_OTARI_PACKAGE} is already installed in pi.")

    root = _hook_find_repo_root(Path.cwd())
    if root is not None:
        _offer_starter_guardrail(root)


def _offer_starter_guardrail(root: Path, repo_only: bool = False) -> None:
    if not _hook_discover_guardrail_files(root):
        moved = _guardrail_moved_notice(root)
        if moved is not None:
            click.echo(moved)
        starter = root / GUARDRAIL_FILE
        if click.confirm(f"No guardrail found in {root}. Create a starter {GUARDRAIL_FILE}?", default=True):
            _refuse_write_outside_repo(root, starter)
            starter.parent.mkdir(parents=True, exist_ok=True)
            starter.write_text(_starter_gates_yaml(root.name), encoding="utf-8")
            click.echo(f"Wrote {starter}. Split it into {GUARDRAIL_DIR}/ when it grows.")
        elif not repo_only and _hook_guardrail_spec(root) is not None:
            click.echo(
                f"Skipping. otari hook will still check your own gates in "
                f"{GuardrailOrigin.USER.directory} here. This repo's gates start once {GUARDRAIL_FILE} or "
                f"{GUARDRAIL_DIR}/ exists; see https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md."
            )
        else:
            click.echo(
                f"Skipping. Every otari hook gate check passes until {GUARDRAIL_FILE} or "
                f"{GUARDRAIL_DIR}/ exists; see https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md."
            )


@click.command(name="setup")
@click.option(
    "--harness",
    type=click.Choice(["claude-code", "codex", "pi"]),
    default="claude-code",
    show_default=True,
    help="Agent integration to configure.",
)
@click.option(
    "--repo-only/--no-repo-only",
    default=None,
    help=(
        "Register the hook to enforce this repo's guardrail alone, leaving out your own in "
        f"{GuardrailOrigin.USER.directory}. Without either flag, an existing registration keeps its choice."
    ),
)
def hook_setup(harness: str, repo_only: bool | None) -> None:
    """Register otari hook in this repository, in a supported agent's own settings.

    Writes or updates a PreToolUse hook entry and a Stop hook entry in the
    harness's own settings file (`.claude/settings.local.json` for claude-code,
    `.codex/hooks.json` for codex) so registering it is not a manual JSON edit.
    Both point at the same otari hook invocation; the harness passes its own
    hook_event_name in the payload, so one callback serves either event. It
    records the absolute path of the binary that ran setup, and, when Git does
    not already ignore it, setup adds it to the local exclude file (see
    `_hook_exclude_settings_file`). Offers to scaffold a starter
    .otari/guardrails.yml
    when this repo has no guardrail yet, and picks the PreToolUse matcher
    (whether it needs to cover the shell tool, the read tool, or both) from
    whatever gates the guardrail turns out to have; Stop needs no matcher.
    Why both are registered unconditionally is in
    https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md.

    `--repo-only` writes that flag into the registered command, so the hook
    enforces this repo's guardrail alone here. The matcher is then picked from
    the repo's own gates, because a matcher widened for a gate the hook will
    not run invokes it on every such tool call for nothing. On claude-code, it
    also warns when `~/.claude/settings.json` registers the hook for every
    repository without the flag, since that registration still runs here.
    A re-run without either flag keeps `--repo-only` when the existing
    PreToolUse registration has it; `--no-repo-only` removes it.
    pi registers through its extension, which has no such flag, so the
    combination is refused rather than silently ignored.
    """
    if harness == "pi":
        if repo_only:
            raise click.ClickException(
                "--repo-only is not supported with --harness pi: the pi-otari extension always applies "
                f"your own gates in {GuardrailOrigin.USER.directory} too."
            )
        _hook_setup_pi()
        return

    root = _hook_find_repo_root(Path.cwd())
    if root is None:
        raise click.ClickException("Not inside a Git repository.")

    setup = _HOOK_SETUP_BY_HARNESS[harness]
    settings_path = root / setup.settings_dir / setup.settings_name
    if repo_only is None:
        repo_only = any("--repo-only" in argv for argv in _registered_otari_hook_argvs(settings_path, "PreToolUse"))
        if repo_only:
            click.echo("Keeping --repo-only from the existing registration; pass --no-repo-only to remove it.")

    _offer_starter_guardrail(root, repo_only)

    needs = _guardrail_matcher_needs(_hook_guardrail_spec(root, repo_only=repo_only))
    matcher_parts = [setup.edit_matcher]
    if needs.read and setup.read_matcher is not None:
        matcher_parts.append(setup.read_matcher)
    if needs.bash:
        matcher_parts.append(setup.command_matcher)
    matcher = "|".join(matcher_parts)

    # No credential: `otari hook` evaluates the guardrail in process and has nothing to authenticate
    # against.
    argv = [_otari_binary_path(), "hook", "--harness", harness]
    if repo_only:
        argv.append("--repo-only")
    command = shlex.join(argv)

    _refuse_write_outside_repo(root, settings_path)
    pretooluse_created = _merge_hook_entry(settings_path, "PreToolUse", command, matcher=matcher)
    click.echo(f"{'Added' if pretooluse_created else 'Updated'} the PreToolUse hook in {settings_path}.")
    uncovered = [
        f"a command gate to also cover {setup.command_matcher}" if not needs.bash else "",
        (
            f"a path gate running at pre_tool_use.read_target to also cover {setup.read_matcher}"
            if not needs.read and setup.read_matcher is not None
            else ""
        ),
    ]
    missing = [item for item in uncovered if item]
    click.echo(f"Matcher: {matcher}" + (f" (add {', or '.join(missing)})" if missing else ""))

    # Registered unconditionally: path gates fall back to `git status` on Stop and command gates
    # read the transcript there, which PreToolUse alone loses.
    stop_created = _merge_hook_entry(settings_path, "Stop", command)
    click.echo(f"{'Added' if stop_created else 'Updated'} the Stop hook in {settings_path}.")
    excluded = _hook_exclude_settings_file(root, settings_path)
    if excluded is not None:
        click.echo(excluded)

    if repo_only and harness == "claude-code":
        global_settings_path = _hook_global_registration_without_repo_only()
        if global_settings_path is not None:
            click.echo(
                f"{global_settings_path} also registers otari hook without --repo-only, so it still "
                "enforces your own gates here. Adding the flag there turns them off in every repository "
                "that entry covers, so to keep them elsewhere remove that entry and register the hook "
                "per repository instead."
            )
