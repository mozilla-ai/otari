"""`otari hook setup`: register Agent Guardrails hooks and starter policies for coding harnesses."""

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
    """Whether any path gate here declares `pre_tool_use.read_target`.

    The one `runs` value that decides whether a tool matcher needs a group,
    because it is the only one naming a tool no other gate type reaches: an
    edit gate and a read gate are the same type and differ only here.
    """
    return any(isinstance(gate, PathGate) and "pre_tool_use.read_target" in gate.runs for gate in spec.gates)


class _MatcherNeeds(NamedTuple):
    """Which PreToolUse matcher groups this guardrail gives work to, beyond the edit tools.

    The edit group is unconditional (a path gate at either `pre_tool_use`
    source is the common case, and `stop.working_tree` needs no matcher at
    all), so only these two are decided per guardrail.
    """

    bash: bool
    read: bool


def _guardrail_matcher_needs(spec: PolicySpec | None) -> _MatcherNeeds:
    """Which matcher groups this repo's composed guardrail earns.

    A missing or unparseable guardrail (``None``) earns neither, the narrowest
    matcher: setup cannot know what a broken guardrail would have wanted.

    `bash` deliberately does not consult any gate's `runs`, which looks like it
    should matter and does not: no `runs` value a path gate can name is
    collectable from a Bash call. `pre_tool_use.edit_target` and
    `pre_tool_use.read_target` both need a tool that declares a path, and a
    Bash call declares none; `stop.working_tree` is not readable at PreToolUse
    at all. Only a command gate gives the Bash matcher anything to do. That
    changes the day a source for shell write or read targets exists, and not
    before.

    `read` is the opposite: it turns on `runs` alone, since a read gate and an
    edit gate are the same `path` type and nothing else tells them apart.
    """
    if spec is None:
        return _MatcherNeeds(bash=False, read=False)
    return _MatcherNeeds(
        bash=any(isinstance(gate, CommandGate) for gate in spec.gates),
        read=_policy_checks_reads(spec),
    )


def _policy_header(repo_name: str) -> str:
    """The `schema_version`/`policy` preamble both policy writers emit.

    One function rather than two near-identical strings, so a schema bump is
    one edit. The id is quoted because a directory name is not guaranteed to
    be a bare YAML scalar: one containing ": " or leading with "*"/"&"/"@"
    parses as something else entirely, or not at all.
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
    """A four-gate starter policy, chosen to teach `runs` rather than to be useful.

    One gate of each shape a `runs` value can take: a command gate, which can
    only ever refuse a call before it happens, and a path gate naming both
    moments, which is what most real rules want. Between them a reader sees
    that the field is a real choice and that the two halves of an entry say
    different things.

    The last two are a read gate and the command gate it needs beside it. A
    read gate on its own sees the harness's read tool and nothing a shell
    command reads, which `otari guardrails validate` warns about, so shipping
    the read gate alone would hand every new repository a warning instead of
    the pattern that answers it.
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
        # Both moments: the first refuses an edit tool before it writes, the
        # second catches anything else (a shell redirect, a script) once the
        # turn is over. Neither alone covers a path.
        #
        # A path nothing legitimately generates, on purpose. A gate over a
        # generated file warns on the very command that regenerates it, which
        # is the trap this repo's own policy documents (see the pyproject
        # gate in .otari/guardrails/generated-artifacts.yml).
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
        # The pair the read gate above needs. A read gate sees the harness's
        # read tool and nothing a shell command reads, and unlike a write
        # nothing catches that afterwards, so the shell side is a gate of its
        # own or it is not covered at all.
        #
        # One bare token rather than a list of readers, because a phrase's
        # words must appear unbroken: `head .env` would miss `head -5 .env`,
        # and the readers are unbounded anyway (`awk`, `xxd`, `source`).
        # Naming the path catches the readers that take it as an argument, at
        # the cost of also firing on a command that only mentions it.
        #
        # `**/.env` is a path glob, so the gate mirrors the read gate above:
        # it catches `./.env`, an absolute path and a subdirectory, which a
        # bare token cannot. Neither spelling reaches an interpreter or a
        # shell glob the agent types itself (`cat .en?`).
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
    """A registered hook command's argv when it runs `otari hook`, else None.

    The executable is matched by name, so an entry naming otari on `PATH` and one naming an
    install path are both recognized as the same registration.
    """
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    if len(argv) >= 2 and Path(argv[0]).stem == "otari" and argv[1] == "hook":
        return argv
    return None


def _merge_hook_entry(settings_path: Path, event: str, command: str, *, matcher: str | None = None) -> bool:
    """Add or update an `event` hook entry (e.g. "PreToolUse", "Stop") pointing at otari hook.

    `matcher` is omitted (no key at all, not a null one) for an event that
    is not tool-scoped, `Stop` being the one this integration registers:
    Claude Code's own Stop hooks carry no `matcher`, unlike `PreToolUse`'s.

    Returns True if a new entry was appended, False if otari hook was already
    registered here, whatever flags or executable path that entry named, and
    those registrations were reused. Every otari hook item in the event is
    rewritten, not just the first, because Claude Code runs every entry whose
    matcher matches and one left behind would keep enforcing what the others
    no longer do. An entry holding sibling hook commands keeps its own matcher
    and otari's hook item moves to an entry of its own, because a matcher
    covers every command in its entry and narrowing one here would narrow it
    for the siblings too. Only that item's `command` is written, so another
    field on it survives either way. Every other key in the file, including
    other hooks and permissions and other events, is preserved untouched.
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
    """Refuse to write `path` when a symlink on the way to it leaves `root`.

    A repository can ship the file, or a directory above it, as a symlink, and
    a write that follows one lands wherever the repository chose: the user's
    own `~/.claude/settings.json`, say.
    """
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise click.ClickException(
            f"{path.relative_to(root)} resolves to {resolved}, outside this repository, so it was not written."
        )


_HOOK_GIT_TIMEOUT_SECONDS = 10


def _hook_git(root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    """Run one Git command in `root`, or None when Git cannot run at all.

    Inside a Git hook, Git exports `GIT_DIR`, `GIT_WORK_TREE` and `GIT_INDEX_FILE`, which override `cwd`.
    They are dropped, as in `_hook_list_files`, so every answer is about the repository at `root`
    and not about whichever repository ran the hook.

    Unlike `_guardrails_git`, a failure to launch, or a timeout, is not a user
    error here: the caller has a sensible fallback and says nothing.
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
    """The last line of an exclude file, read the way Git reads it.

    Git ends a line at LF only, keeps leading spaces as part of the pattern, and
    drops one trailing CR from a CRLF file. `str.splitlines` and `str.strip`
    disagree on all three, and would call two different patterns the same rule.
    """
    for line in reversed(existing.split(b"\n")):
        if line:
            return line[:-1] if line.endswith(b"\r") else line
    return b""


def _hook_exclude_settings_file(root: Path, settings_path: Path) -> str | None:
    """Keep a written settings file out of Git, through the repository's local exclude file.

    The registration names the absolute path of the binary that ran setup, so
    committing this file points every teammate's hook at a path that does not
    exist on their machine (and leaks the author's directory layout).
    `.git/info/exclude` is local and never committed, which is what a
    per-machine path wants. A file Git already ignores, through `.gitignore`
    or a global excludes file, is left alone. Otherwise the rule is appended,
    and Git is asked again afterwards: a rule that negates the path keeps it
    visible, and setup says so rather than report a file as excluded when it
    is not. Returns the line to print, or None when Git cannot run here, `root`
    is not the top level of a repository, or the file is already ignored.
    """
    # `root` is the first ancestor holding `.git`, which is not necessarily
    # Git's top level, and a repo-relative path is only meaningful against the
    # latter.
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
    # An exclude rule does nothing to a file already in the index, so this case
    # is worth saying out loud rather than appending a line that cannot help.
    # `--error-unmatch` answers for a staged file too, hence the wording.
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
        # Raw bytes, because `read_text` translates a lone trailing CR to a newline and the
        # separator decision below would then join the rule to the line above it.
        existing = exclude_path.read_bytes() if exclude_path.is_file() else b""
        # The file ends with the rule already: a later negation is what undid it, and appending
        # another copy would not change that answer, so this run only reports what it finds.
        if _git_last_exclude_line(existing) != relative.encode():
            exclude_path.parent.mkdir(parents=True, exist_ok=True)
            separator = b"" if not existing or existing.endswith(b"\n") else b"\n"
            with exclude_path.open("ab") as handle:
                handle.write(separator + f"{relative}\n".encode())
    except OSError:
        return None
    # A negation in a `.gitignore` outranks this file however the two are ordered, and one in the
    # exclude file itself unties only until the rule above is appended. Asking Git is what tells
    # the two apart, and success is only claimed for the arrangement it reports as ignored.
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
    """Where one harness reads its own hook registration from, and the matcher vocabulary
    (see _HOOK_EDIT_TOOL_PATH_FIELDS, _CODEX_PATCH_TOOL_NAME, _HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS)
    its own PreToolUse dispatch expects. Codex's own upstream docs say "exec" is accepted as a
    matcher alias for what its payload actually reports as tool_name "code_mode_exec"; that has
    not been confirmed against a real dispatch, so `command_matcher` below names both literally
    rather than depend on the alias translation actually being implemented.
    """

    settings_dir: str
    settings_name: str
    edit_matcher: str
    command_matcher: str
    read_matcher: str | None


_HOOK_SETUP_BY_HARNESS = {
    "claude-code": _HookSetup(".claude", "settings.local.json", "Edit|Write|NotebookEdit", "Bash", "Read"),
    # Codex has no read tool to match: its reads go through the shell, so a
    # read gate is not collectable there at all and the command matcher is
    # already the only thing that could see one.
    "codex": _HookSetup(".codex", "hooks.json", "apply_patch", "Bash|exec|code_mode_exec", None),
}


def _registered_otari_hook_argvs(settings_path: Path, event: str | None = None) -> list[list[str]]:
    """The argv of every otari hook registration in a harness settings file, in `event` or across all events.

    A missing or unreadable file, or one not shaped like a settings file, registers nothing.
    """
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
    """Claude Code's user settings file, if it registers otari hook there without `--repo-only`.

    That registration runs in every repository on this machine, so it would still enforce the
    person's own gates in a repository whose own entry just turned them off.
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
    """Install or update the pi-otari extension user-wide, then offer a starter guardrail inside a repo.

    pi has no hook settings file: the extension registers the callback
    itself and invokes `otari hook --harness pi`, so nothing is written under
    `.claude` or `.codex`. `pi list` runs from `_hook_judge_workdir()` so a
    package installed only for the current project is not mistaken for one
    every pi call can load (see `_pi_user_extension`).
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
    """Offer to scaffold a starter guardrail when `root` has none; shared by every harness's setup."""
    # The single file, not a directory holding one: it is the smaller thing to
    # start with, and splitting it later is moving gates into
    # `.otari/guardrails/` rather than a migration.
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

    # No credential, and no prompt for one: `otari hook` evaluates the
    # guardrail in process and has nothing to authenticate against.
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

    # Registered unconditionally, not only when the policy has a gate that
    # benefits: path already falls back to `git status` on Stop
    # (catching a Bash-written change PreToolUse never saw coming), and
    # command_if_changed/command now read real command evidence there
    # too (from the session's own transcript; see cli/docs/agent-guardrails.md). A
    # PreToolUse-only install left both silently unreachable.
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
