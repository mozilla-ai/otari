from __future__ import annotations

import json
import os
import re
import subprocess
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

import click
import yaml

from otari_agent._hook_setup import _policy_checks_reads, _policy_header
from otari_agent.domain.check import PolicyCheckError, check_policy
from otari_agent.domain.evaluators import matched_changed_paths
from otari_agent.domain.policy import (
    MAX_POLICY_FILES,
    PolicyError,
    PolicyFile,
    parse_policy,
    parse_policy_file,
)
from otari_agent.domain.types import (
    CommandGate,
    CommandIfChangedGate,
    EvidenceScope,
    GateResult,
    GateSpec,
    JudgeGate,
    Outcome,
    PolicySpec,
    RunsAt,
    VerifierGate,
    by_priority,
)
from otari_agent.domain.validation import validate_policy
from otari_agent.hook import (
    _GUARDRAIL_SUFFIXES,
    _HOOK_CHECK_MAX_GATES_PER_RUN,
    _HOOK_JUDGE_DEFAULT_MODEL,
    _HOOK_PI_JUDGE_DEFAULT_MODEL,
    GUARDRAIL_DIR,
    GUARDRAIL_FILE,
    GuardrailFile,
    GuardrailOrigin,
    GuardrailReadError,
    _DiffRange,
    _git_env,
    _guardrail_file_name,
    _guardrail_file_origin,
    _guardrail_moved_notice,
    _guardrails_relative_to,
    _hook_collect_check_verdicts,
    _hook_collect_judge_verdicts,
    _hook_discover_guardrail_files,
    _hook_find_repo_root,
    _hook_guardrail_files,
    _hook_judge_workdir,
    _hook_load_guardrail,
    _hook_nested_env,
    _hook_repo_files,
    _hook_resolve_judge_cli,
    _hook_strip_judge_code_fence,
    _hook_untracked_paths,
    _JudgedChange,
    _JudgeSettings,
    _max_judges_option,
    _parse_judge_cli,
    _pi_final_text,
    _pi_print_argv,
    _resolve_verifier,
    _verifier_scope,
    _verifier_scopes,
    _VerifierRefusedError,
)

# CLAUDE.md is a one-line @AGENTS.md import here and elsewhere, so it carries real content only when
# AGENTS.md is missing.
_GATES_GENERATE_DEFAULT_SOURCE_NAMES = ("AGENTS.md", "CLAUDE.md")
_GATES_GENERATE_DEFAULT_CLI_ORDER = ("claude", "codex", "pi")
_GATES_GENERATE_TIMEOUT_SECONDS = 300
_GATES_GENERATE_MAX_SOURCE_BYTES = 200 * 1024
_GATES_GENERATE_MAX_PROPOSALS = 15

_GATES_GENERATE_SCHEMA_REFERENCE = """A gate is one YAML mapping with these fields:

Common to every gate: `id` (unique, short, kebab-case, at most 200 characters),
`type`, `enforcement` (`required` or `advisory`), and `runs`, a
non-empty list naming when the gate runs and what it can see there.

`message` is optional and each gate type has a generic fallback, so propose one
only where it says something the gate's own fields do not: the mitigation to
apply instead ("use --force-with-lease"), or the doc section the rule came
from. On a `judge` gate, propose one only if it names the mitigation; a message that
restates the rubric sitting one field above it is the same sentence twice. Each gate
type accepts only certain `runs` values, and there is no default:

- path: `pre_tool_use.edit_target`, `pre_tool_use.read_target`, `stop.working_tree`, or any combination
- command: `pre_tool_use.command`
- command_if_changed: `stop.session`
- judge: `stop.session`
- verifier: `stop.verifier`

`pre_tool_use.edit_target` is the path an Edit/Write/NotebookEdit call names
before it runs, so a match refuses the write. It cannot see a path a shell
command writes (a redirect, sed -i, cp, a script). `stop.working_tree` is what
git status reports once the turn is over: complete whatever wrote the file, but
always after the fact. Propose both for a path gate unless the path is
only ever written by a build or a generator, in which case propose
`[stop.working_tree]` alone, because no tool call will ever name it.

`pre_tool_use.read_target` is the path a Read call names before it runs, so a
match refuses the read and the file's contents never enter the transcript.
Propose it only for a rule about *reading* a file (a secret, a credential, a
key), never as an extra entry on a "do not hand-edit this" gate, where it would
refuse merely looking at the file. It cannot see a shell read (cat, less), and
unlike a write there is no `stop` value that catches one afterwards, because a
read changes nothing: if the doc also wants shell reads refused, propose a
separate command gate for that.

- path: fails when a changed path matches one of `forbidden`, a list
  of repo-relative POSIX globs (`*` within one path segment, at most one `**`
  crossing segments per glob). Use for "this generated/forbidden file must
  never be hand-edited".
- command: fails when a run command matches one of `forbidden`, a list
  of shell phrases (e.g. "npm install", "git push --force"), matched as a
  contiguous token run, not a substring. Use for "use tool X, not tool Y".
- command_if_changed: fails when a path matching `when_changed` (same glob
  grammar as path) changed but none of `require` (same phrase
  grammar as command) ran. Use for "if this generated artifact
  changed, its generator command must have run".
- verifier: a repo-local verifier script's own exit code decides the
  outcome (0 pass, 1 fail, anything else error). Needs `verifier`, a
  repo-relative path. Only propose this when the doc names, or clearly
  implies, a script that already exists in the repo; never invent a path.
- judge: a model verdict against a free-text `rubric`. `enforcement` MUST be
  `advisory` (a required judge gate is invalid and will be rejected). Use
  only for a genuinely subjective rule no mechanical check can express;
  prefer one of the other four types whenever the rule is checkable
  mechanically.

Optional on command_if_changed/judge/verifier: `when_changed` (same glob
grammar as path's `forbidden`) scopes when the gate applies; required
for command_if_changed, optional (defaults to "always") for the other two.
"""


def _gates_generate_build_prompt(*, doc_name: str, doc_text: str, existing_ids: frozenset[str]) -> str:
    existing_ids_text = ", ".join(sorted(existing_ids)) if existing_ids else "(none yet)"
    return (
        "You are proposing gates for an otari guardrail: mechanical "
        "rules a coding agent's own hook checks against its working tree and "
        "commands before proceeding.\n\n"
        f"{_GATES_GENERATE_SCHEMA_REFERENCE}\n"
        f"Gate ids already used in this policy (never reuse one of these): {existing_ids_text}\n\n"
        f"Read the following repo doc ({doc_name}) and propose gates only for rules "
        "that are clear, specific, and checkable the way described above: an "
        "instruction to never hand-edit a named generated file, a preference for one "
        "command/tool over another, an 'if X changed, run Y' pairing, or (rarely, "
        "advisory only) a genuinely subjective style rule. Do not propose a gate for "
        "a rule that is vague, purely descriptive, or needs context this doc does not "
        f"give (a concrete file path, command, or script path). Propose at most "
        f"{_GATES_GENERATE_MAX_PROPOSALS} gates, clearest and most confidently "
        "mechanical first.\n\n"
        "Reply with ONLY a JSON array of gate objects: no markdown fence, no prose "
        "before or after. An empty array `[]` is a fine answer if nothing in the doc "
        "is a good fit.\n\n"
        f"--- {doc_name} ---\n{doc_text}\n--- end of {doc_name} ---\n"
    )


def _gates_generate_run_cli(argv: list[str], prompt: str, *, label: str) -> str:
    """Runs from `_hook_judge_workdir()` because a repo guardrail can register `otari hook` on Stop,
    which would fire for this call too.
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, resolved executable path
            argv,
            input=prompt,
            cwd=_hook_judge_workdir(),
            env=_hook_nested_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=_GATES_GENERATE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise click.ClickException(f"{label} did not respond within {_GATES_GENERATE_TIMEOUT_SECONDS}s.") from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"Could not run {label}: {exc}") from exc

    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise click.ClickException(f"{label} exited {result.returncode}: {detail[:2000]}")
    return result.stdout


def _gates_generate_call_claude_p(claude_path: str, model: str | None, prompt: str) -> str:
    argv = [claude_path]
    if model:
        argv += ["--model", model]
    argv += ["--tools", "", "--strict-mcp-config", "-p"]
    return _gates_generate_run_cli(argv, prompt, label="claude -p")


def _gates_generate_call_codex_exec(codex_path: str, model: str | None, prompt: str) -> str:
    argv = [codex_path, "exec", "-"]
    if model:
        argv += ["--model", model]
    # Same flags as `_hook_call_codex_exec`: sandbox bounds tool calls on attacker-influenceable doc
    # text; `--ephemeral` leaves no rollout file.
    argv += [
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--ephemeral",
        "--color",
        "never",
    ]
    return _gates_generate_run_cli(argv, prompt, label="codex exec")


def _gates_generate_call_pi_p(pi_path: str, model: str | None, prompt: str) -> str:
    return _pi_final_text(_gates_generate_run_cli(_pi_print_argv(pi_path, model, judge=False), prompt, label="pi -p"))


def _gates_generate_call_cli(cli_name: str, cli_path: str, model: str | None, prompt: str) -> str:
    if cli_name == "pi":
        return _gates_generate_call_pi_p(cli_path, model, prompt)
    if cli_name == "codex":
        return _gates_generate_call_codex_exec(cli_path, model, prompt)
    return _gates_generate_call_claude_p(cli_path, model, prompt)


def _gates_generate_parse_response(raw: str) -> list[dict[str, Any]]:
    text = _hook_strip_judge_code_fence(raw)
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise click.ClickException(f"Model did not return valid JSON: {raw[:2000]!r}") from exc
    if isinstance(parsed, dict) and isinstance(parsed.get("gates"), list):
        parsed = parsed["gates"]
    if not isinstance(parsed, list):
        raise click.ClickException(f"Model did not return a JSON array of gate proposals: {raw[:2000]!r}")
    return [item for item in parsed if isinstance(item, dict)][:_GATES_GENERATE_MAX_PROPOSALS]


def _gates_generate_validate_gate(gate_dict: dict[str, Any]) -> None:
    """Runs the gate through `parse_policy` so a hallucinated field or a `required` judge gate is
    caught before appending.
    """
    skeleton = {"schema_version": "1.0", "policy": {"id": "guardrails-generate/preview"}, "gates": [gate_dict]}
    parse_policy(yaml.safe_dump(skeleton, sort_keys=False, allow_unicode=True), source="proposed gate")


def _gates_generate_dump(gate_dict: dict[str, Any]) -> str:
    return yaml.safe_dump(gate_dict, default_flow_style=False, sort_keys=False, allow_unicode=True)


_GATES_GENERATE_DUMP_KEY_LINE = re.compile(r"^(\s*)([A-Za-z_][\w]*):(.*)$")


def _gates_generate_describe_gate(gate_dict: dict[str, Any]) -> str:
    """Only a list-item line is dimmed, since a wrapped `rubric` or `message` has `key:` only on its
    first physical line.
    """
    lines = []
    for line in _gates_generate_dump(gate_dict).rstrip("\n").split("\n"):
        key_match = _GATES_GENERATE_DUMP_KEY_LINE.match(line)
        if key_match:
            indent, key, rest = key_match.groups()
            lines.append(f"{indent}{click.style(key, fg='cyan', bold=True)}:{rest}")
        elif line.lstrip().startswith("- "):
            lines.append(click.style(line, dim=True))
        else:
            lines.append(line)
    return "\n".join(lines)


def _gates_generate_read_choice(message: str, choices: str, default: str) -> str:
    """`click.getchar()` without a tty opens `/dev/tty`, which raises a plain OSError, not a click
    exception, when no such device exists.
    """
    while True:
        click.echo(click.style(message, fg="cyan"), nl=False)
        try:
            raw = click.getchar(echo=True)
            click.echo("")
        except OSError:
            # The message is already on screen; read a plain line rather than let click.prompt print
            # it again.
            try:
                raw = input()
            except EOFError:
                # No stdin at all is not Enter: an empty line takes `default`, "y" for the "use this
                # CLI?" prompt, which would make a model call nobody asked for.
                return "n" if "n" in choices else default
        key = raw.strip().lower()
        if key in ("", "\r", "\n"):
            return default
        if key[0] in choices:
            return key[0]
        click.secho(f"Press one of: {', '.join(choices)} (or Enter for {default!r}).", fg="red")


def _gates_generate_render_list_item(gate_dict: dict[str, Any], indent: str = "  ") -> str:
    """`indent` follows the file's own items, since YAML wants every item of a block sequence at one
    column and column 0 is valid.
    """
    lines = _gates_generate_dump(gate_dict).rstrip("\n").split("\n")
    continuation = " " * (len(indent) + 2)
    rendered = [f"{indent}- {lines[0]}", *(f"{continuation}{line}" for line in lines[1:])]
    return "\n".join(rendered) + "\n"


def _gates_generate_existing_item_indent(lines: list[str], gates_line_idx: int) -> str:
    for line in lines[gates_line_idx + 1 :]:
        stripped = line.lstrip()
        if stripped.startswith("- "):
            return line[: len(line) - len(stripped)]
        if stripped and not stripped.startswith("#") and not line.startswith((" ", "\t")):
            break
    return "  "


def _gates_generate_find_source(root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for name in _GATES_GENERATE_DEFAULT_SOURCE_NAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate
    raise click.ClickException(f"No AGENTS.md or CLAUDE.md found in {root}. Pass --source to name a different file.")


def _gates_generate_append(gates_file: Path, repo_name: str, gate_dict: dict[str, Any]) -> None:
    """Splices raw text to keep hand-written comments; nothing is written until `parse_policy`
    accepts it, since `otari hook` fails open on a broken policy.
    """
    if not gates_file.is_file():
        header = _policy_header(repo_name)
        gates_file.parent.mkdir(parents=True, exist_ok=True)
        _gates_generate_write_checked(gates_file, header + _gates_generate_render_list_item(gate_dict))
        return

    lines = gates_file.read_text(encoding="utf-8").splitlines(keepends=True)
    gates_line_idx = next((i for i, line in enumerate(lines) if line.rstrip("\n") == "gates:"), None)
    if gates_line_idx is None:
        raise click.ClickException(f"Could not find a top-level 'gates:' key in {gates_file}.")

    item_indent = _gates_generate_existing_item_indent(lines, gates_line_idx)
    end_idx = len(lines)
    for i in range(gates_line_idx + 1, len(lines)):
        if lines[i].strip() == "":
            continue
        # A column-0 line that is itself one of the sequence's items ends nothing: PyYAML's dump
        # style writes every item there.
        if not lines[i].startswith((" ", "\t")) and not lines[i].lstrip().startswith("- "):
            end_idx = i
            break

    gate_block = _gates_generate_render_list_item(gate_dict, item_indent)
    new_lines = [*lines[:end_idx], "\n", *gate_block.splitlines(keepends=True), *lines[end_idx:]]
    _gates_generate_write_checked(gates_file, "".join(new_lines))


def _joins_the_composed_set(target: Path, root: Path) -> bool:
    """Both sides are resolved because two spellings of one path compare unequal (`/tmp` links to
    `/private/tmp` on macOS).
    """
    base = Path.home() if _guardrail_file_origin(target, root) is GuardrailOrigin.USER else root
    if target == (base / GUARDRAIL_FILE).resolve():
        return True
    return target.suffix in _GUARDRAIL_SUFFIXES and target.is_relative_to((base / GUARDRAIL_DIR).resolve())


def _generate_target(root: Path) -> Path:
    single = root / GUARDRAIL_FILE
    if single.is_file() or not (root / GUARDRAIL_DIR).is_dir():
        return single
    return root / GUARDRAIL_DIR / "generated.yml"


def _gates_generate_write_checked(gates_file: Path, new_text: str) -> None:
    try:
        parse_policy(new_text, source=str(gates_file))
    except PolicyError as exc:
        raise click.ClickException(
            f"Appending to {gates_file} would produce a guardrail that no longer parses ({exc}); left it unchanged."
        ) from exc
    gates_file.write_text(new_text, encoding="utf-8")


def _gates_generate_parse_edit(edited: str | None, *, fallback: dict[str, Any]) -> dict[str, Any]:
    if edited is None:
        click.echo("No changes made.")
        return fallback
    try:
        parsed = yaml.safe_load(edited)
    except yaml.YAMLError as exc:
        click.echo(f"Edited text is not valid YAML ({exc}); keeping the previous version.")
        return fallback
    if not isinstance(parsed, dict):
        click.echo("Edited gate must be a YAML mapping; keeping the previous version.")
        return fallback
    return parsed


@click.group(
    name="guardrails",
    short_help="Agent Guardrails: check and generate this repo's own rules.",
)
def guardrails() -> None:
    """Agent Guardrails: this repo's rules in .otari/, plus your own in ~/.otari/."""


@guardrails.command(name="generate")
@click.option(
    "--source",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Doc to read candidate rules from. Defaults to AGENTS.md, then CLAUDE.md, in the repo root.",
)
@click.option(
    "--guardrail-file",
    "guardrail_file_option",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=(
        f"Guardrail file to append accepted gates to. Defaults to {GUARDRAIL_FILE}, or "
        f"{GUARDRAIL_DIR}/generated.yml in a repo that keeps its guardrail as a directory."
    ),
)
@click.option(
    "--cli",
    "cli_override",
    callback=_parse_judge_cli,
    default=None,
    envvar="OTARI_GUARDRAILS_GENERATE_CLI",
    help=(
        "Comma-separated, ordered CLI backend(s) to try (claude, codex, pi). Defaults to claude, "
        "then codex, then pi, whichever is found on PATH first."
    ),
)
@click.option(
    "--model",
    default=None,
    envvar="OTARI_GUARDRAILS_GENERATE_MODEL",
    help="Model the resolved CLI uses for its one generation call. Left unset uses that CLI's own default model.",
)
def guardrails_generate(
    source: Path | None,
    guardrail_file_option: Path | None,
    cli_override: tuple[str, ...] | None,
    model: str | None,
) -> None:
    """Propose guardrail gates from a repo's own AGENTS.md/CLAUDE.md, one at a time.

    Resolves a locally installed model CLI (`claude -p`, `codex exec` or `pi -p`,
    whichever is found on PATH first; no otari server is called directly, and
    the doc goes wherever that CLI's own default model is configured to send it)
    and asks the user to confirm it before sending the doc anywhere. Walks
    the proposals one at a time, screen cleared between each so only the
    current candidate is on screen: shows it and asks
    `[y]es/[n]o/[e]dit/[q]uit`, a single keypress, no Enter needed. A
    rejected or skipped proposal is never written; a proposal whose id
    already exists in the policy is skipped without asking. Every accepted
    gate (edited or not) is validated the same way a submitted policy is
    (`otari_agent.domain.policy.parse_policy`) before it is appended, so a
    hallucinated field or type is caught here, not the first time the hook
    actually runs. See cli/docs/agent-guardrails.md for the gate schema this asks the
    model to stay inside.
    """
    root = _hook_find_repo_root(Path.cwd())
    if root is None:
        raise click.ClickException("Not inside a Git repository.")

    source_path = _gates_generate_find_source(root, source)
    try:
        source_text = source_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise click.ClickException(f"Could not read {source_path} as UTF-8 text: {exc}") from exc
    if len(source_text.encode("utf-8")) > _GATES_GENERATE_MAX_SOURCE_BYTES:
        raise click.ClickException(
            f"{source_path} is larger than {_GATES_GENERATE_MAX_SOURCE_BYTES} bytes; "
            "pass --source to point at a smaller/narrower doc."
        )

    # Resolved, not as typed: `--guardrail-file` accepts any spelling and every check compares
    # against paths under the resolved root.
    default_target = _generate_target(root)
    target = (guardrail_file_option if guardrail_file_option is not None else default_target).resolve()
    target_file = GuardrailFile(target, _guardrail_file_origin(target, root))

    # Asked, not refused: a shared rules directory is a symlink out of the repo, but so is one a
    # repo ships to reach the user's `~/.otari/`.
    if (
        guardrail_file_option is None
        and not target.is_relative_to(root.resolve())
        and _gates_generate_read_choice(
            f"{default_target.relative_to(root)} resolves to {target}, outside this repository. "
            "Append accepted gates there? [y/N]: ",
            "yn",
            "n",
        )
        == "n"
    ):
        raise click.Abort()

    # Before the model call: a file taking the set past MAX_POLICY_FILES makes the hook refuse to
    # compose, which fails open and stops every gate.
    composed = _hook_guardrail_files(root)
    if not target.is_file() and _joins_the_composed_set(target, root) and len(composed) >= MAX_POLICY_FILES:
        user_count = sum(1 for file in composed if file.origin is GuardrailOrigin.USER)
        split = f" ({len(composed) - user_count} in this repo and {user_count} in {GuardrailOrigin.USER.directory})"
        raise click.ClickException(
            f"{root} already composes {len(composed)} guardrail files{split if user_count else ''}, "
            f"the most this build reads ({MAX_POLICY_FILES}). "
            f"Adding {_guardrail_file_name(target_file, root)} would make the "
            "whole guardrail unloadable, so every gate in it would stop being enforced. Pass "
            "--guardrail-file to append to one of the existing files instead."
        )

    # Every id in use anywhere the hook composes, since a duplicate in a second file stops the
    # guardrail loading and enforces nothing.
    existing_ids: dict[str, str] = {}
    for file in dict.fromkeys([*composed, target_file]):
        path = file.path
        if not path.is_file():
            continue
        name = _guardrail_file_name(file, root)
        try:
            existing_spec = parse_policy_file(
                PolicyFile(name=name, body=path.read_text(encoding="utf-8"), gate_id_prefix=file.origin.gate_id_prefix)
            )
        except (OSError, UnicodeDecodeError, PolicyError) as exc:
            # The hook still enforces one owner's gates when the other's files are broken.
            if file.origin is not target_file.origin:
                click.secho(f"{name} does not parse, so its gate IDs were not checked ({exc}).", fg="yellow")
                continue
            raise click.ClickException(f"{path} does not currently parse: {exc}") from exc
        existing_ids.update({gate.id: name for gate in existing_spec.gates})

    candidates = cli_override if cli_override is not None else _GATES_GENERATE_DEFAULT_CLI_ORDER
    resolved = _hook_resolve_judge_cli(candidates)
    if resolved is None:
        raise click.ClickException(f"None of {', '.join(candidates)} was found on PATH. Install one, or pass --cli.")
    cli_name, cli_path = resolved

    try:
        display_source = source_path.relative_to(root)
    except ValueError:
        display_source = source_path

    if (
        _gates_generate_read_choice(
            f"Use {cli_name} ({cli_path}) to read {display_source} and propose gates? [Y/n]: ", "yn", "y"
        )
        == "n"
    ):
        raise click.Abort()

    prompt = _gates_generate_build_prompt(
        doc_name=str(display_source), doc_text=source_text, existing_ids=frozenset(existing_ids)
    )
    click.secho(f"Asking {cli_name} to propose gates from {display_source}...", dim=True)
    raw_output = _gates_generate_call_cli(cli_name, cli_path, model, prompt)
    proposals = _gates_generate_parse_response(raw_output)

    if not proposals:
        click.echo("No gate proposals came back.")
        return

    total = len(proposals)
    accepted = 0
    # Shown after the next clear, which would wipe it otherwise.
    notice: str | None = None
    for index, raw_gate in enumerate(proposals, start=1):
        current: Any = raw_gate
        while True:
            click.clear()
            if notice is not None:
                click.echo(f"{notice}\n")
                notice = None
            click.secho(f"Gate proposal {index} of {total}", fg="cyan", bold=True)
            click.echo()

            if not isinstance(current, dict):
                notice = click.style("Skipping a proposal that is not a mapping.", fg="yellow")
                break
            gate_id = current.get("id")
            if not isinstance(gate_id, str) or not gate_id:
                notice = click.style("Skipping a proposal with no valid 'id'.", fg="yellow")
                break
            composed_id = f"{target_file.origin.gate_id_prefix}{gate_id}"
            if composed_id in existing_ids:
                notice = click.style(f"Skipping {gate_id!r}: already in {existing_ids[composed_id]}.", fg="yellow")
                break

            try:
                _gates_generate_validate_gate(current)
            except PolicyError as exc:
                click.echo(_gates_generate_describe_gate(current))
                click.echo()
                click.secho(f"[{gate_id}] does not pass validation: {exc}", fg="red")
                if _gates_generate_read_choice("Edit it and try again? [y/N]: ", "yn", "n") == "y":
                    current = _gates_generate_parse_edit(click.edit(_gates_generate_dump(current)), fallback=current)
                    continue
                break

            click.echo(_gates_generate_describe_gate(current))
            click.echo()
            choice = _gates_generate_read_choice("Add this gate? [y]es/[n]o/[e]dit/[q]uit: ", "yneq", "n")
            if choice == "y":
                _gates_generate_append(target, root.name, current)
                existing_ids[composed_id] = _guardrail_file_name(target_file, root)
                accepted += 1
                notice = click.style(f"Added {gate_id!r} to {target}.", fg="green")
                break
            if choice == "e":
                current = _gates_generate_parse_edit(click.edit(_gates_generate_dump(current)), fallback=current)
                continue
            if choice == "q":
                click.secho(f"Stopped early. Added {accepted} gate(s) to {target}.", fg="yellow")
                return
            break

    if notice is not None:
        click.echo(notice)
    click.secho(f"Added {accepted} gate(s) to {target}.", fg="green" if accepted else None)


_VALIDATE_LABEL_WIDTH = 9


def _declared_in(result: GateResult) -> str:
    return f" in {result.source}" if result.source else ""


def _guardrails_probe_verifier(repo_root: Path, verifier: str, origin: GuardrailOrigin) -> str | None:
    """Adds the executable-bit check to `_hook_run_check_verifier`'s resolution, since the real run
    would report `error`, which blocks a required gate.
    """
    scope = _verifier_scope(repo_root, origin)
    try:
        script_path = _resolve_verifier(scope, verifier)
    except _VerifierRefusedError as exc:
        return f"{exc}, so the hook refuses to run it."
    if not script_path.is_file():
        return f"verifier {verifier!r} does not exist."
    if not os.access(script_path, os.X_OK):
        return f"verifier {verifier!r} is not executable; `chmod +x {scope.base_label}{verifier}`."
    return None


def _guardrails_repo_relative(repo_root: Path, path: str) -> tuple[str, str]:
    """The PreToolUse branch resolves a symlink but Stop's `git status` reports the tracked name, so
    a gate on the link's name needs both spellings.
    """
    candidate = repo_root / path
    # normpath, not resolve: it collapses `.` and `..` lexically, which keeps a link's own name
    # intact for the Stop spelling.
    lexical = Path(os.path.normpath(candidate))
    # The directory is resolved but the final name left alone, so a symlinked file is not turned
    # into its target.
    anchored = lexical.parent.resolve() / lexical.name
    resolved = candidate.resolve()
    root_resolved = repo_root.resolve()
    working_tree = (
        _guardrails_relative_to(lexical, repo_root)
        or _guardrails_relative_to(anchored, root_resolved)
        or _guardrails_relative_to(resolved, root_resolved)
    )
    if working_tree is None:
        raise click.ClickException(
            f"--path {path!r} is outside {repo_root}; a guardrail can only name paths inside the repo."
        )
    # Falls back to the working-tree spelling since `hook` also submits the lexical spelling, so a
    # symlink's own name is evaluated.
    return _guardrails_relative_to(resolved, root_resolved) or working_tree, working_tree


class _DryRunMoment(NamedTuple):
    heading: str
    paths: list[str]
    path_source: RunsAt | None
    commands: list[str]
    command_scope: EvidenceScope


def _guardrails_dry_run(spec: PolicySpec, moment: _DryRunMoment, *, judge_gate_limit: int) -> None:
    """Judge and verifier gates at Stop are reported by whether `when_changed` selects them, not by
    outcome; the preview applies the hook's per-Stop caps.
    """
    try:
        check = check_policy(
            spec,
            paths=moment.paths,
            commands=moment.commands,
            path_source=moment.path_source,
            command_scope=moment.command_scope,
        )
    except PolicyCheckError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo()
    click.echo(moment.heading)
    changed = tuple(moment.paths)

    # Mirrors `_hook_collect_judge_verdicts`/`_hook_collect_check_verdicts`: filter by when_changed,
    # order by priority, then take the first N.
    def applies(gate: JudgeGate | VerifierGate) -> bool:
        return not gate.when_changed or bool(matched_changed_paths(gate.when_changed, changed))

    judges = by_priority([gate for gate in spec.gates if isinstance(gate, JudgeGate) and applies(gate)])
    verifiers = by_priority([gate for gate in spec.gates if isinstance(gate, VerifierGate) and applies(gate)])
    running = {gate.id for gate in judges[:judge_gate_limit]} | {
        gate.id for gate in verifiers[:_HOOK_CHECK_MAX_GATES_PER_RUN]
    }

    elsewhere = 0
    for gate, result in zip(spec.gates, check.results, strict=True):
        if isinstance(gate, JudgeGate | VerifierGate) and moment.command_scope == "session":
            kind = "judge" if isinstance(gate, JudgeGate) else "verifier"
            limit = judge_gate_limit if kind == "judge" else _HOOK_CHECK_MAX_GATES_PER_RUN
            if gate.when_changed and not matched_changed_paths(gate.when_changed, changed):
                click.echo(f"  {'skipped':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({kind}, when_changed does not match)")
            elif gate.id not in running:
                click.secho(
                    f"  {'skipped':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({kind}, past the {limit}-gate cap "
                    "for one Stop event)",
                    fg="yellow",
                )
            else:
                cost = ", one model call" if kind == "judge" else ""
                click.echo(f"  {'would run':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({kind}, {gate.enforcement}{cost})")
        elif result.outcome is Outcome.FAIL:
            click.secho(
                f"  {'fires':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({gate.enforcement}){_declared_in(result)}",
                fg="yellow",
            )
        elif result.outcome is Outcome.PASS:
            click.echo(f"  {'quiet':<{_VALIDATE_LABEL_WIDTH}}  {gate.id} ({gate.enforcement})")
        else:
            elsewhere += 1
    if elsewhere:
        click.echo(f"  {elsewhere} gate(s) do not apply here.")


@guardrails.command(name="validate")
@click.option(
    "--guardrail-file",
    "guardrail_file_option",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=(
        "Check this one file on its own, the way a shared snippet is checked before it is dropped in. "
        "Defaults to everything the repo composes."
    ),
)
@click.option(
    "--command",
    "dry_run_commands",
    multiple=True,
    help="Dry run this shell command against the guardrail. Repeatable.",
)
@click.option(
    "--path",
    "dry_run_paths",
    multiple=True,
    help="Dry run this repo-relative path against the guardrail. Repeatable.",
)
@click.option(
    "--repo-only",
    is_flag=True,
    help=f"Check this repo's guardrail alone, without your own in {GuardrailOrigin.USER.directory}.",
)
@click.option("--strict", is_flag=True, help="Exit non-zero on a warning too, not only on an error.")
@_max_judges_option
def guardrails_validate(
    guardrail_file_option: Path | None,
    dry_run_commands: tuple[str, ...],
    dry_run_paths: tuple[str, ...],
    repo_only: bool,
    strict: bool,
    max_judges: int,
) -> None:
    """Check this repo's guardrail without running it, and try it against a command or a path.

    Checks everything the hook composes: `.otari/guardrails.yml` where a repo
    keeps one file, and every `.yml`/`.yaml` under `.otari/guardrails/`,
    nested ones included.
    It checks the same files under `~/.otari/` too, and lists which gates come from there.
    Cross-file problems are found here and only here,
    because no single file can show them: a gate id declared twice across the
    set, or more judge gates in total than one Stop event will run.
    `--guardrail-file` narrows it back to one file, which is how a snippet
    from somewhere else is checked before being dropped in. Its globs are checked against this repo's files too,
    since naming one file and one tree says they should match here.
    `--repo-only` leaves out the files under `~/.otari/`, so a personal warning cannot fail `--strict` on a repo.

    Offline and gateway-free: it parses the guardrail the same way a
    submitted one is parsed, then reports what running it would have taught
    the hard way. An error is a gate that cannot do its job (a missing or
    unrunnable verifier script). A warning is a gate that runs and may not
    mean what its author intended: a `when_changed` glob that matches no file in
    this repo's own gates, a `**` glob that cannot reach the
    repository root, a one-token forbidden phrase that also refuses commands
    merely mentioning the word, a path gate blind to every shell write, more
    judge gates than one Stop event evaluates. A warning never fails on its
    own, since each has a legitimate exception; `--strict` is what makes one
    non-zero, for CI.
    A gate whose design a warning describes names that warning's code in its own `accept_warnings`.
    The warning is then printed as accepted, and `--strict` does not count it.

    `--command` and `--path` answer the other question, "does it say
    what I think it says", by evaluating the guardrail against evidence you
    supply at each moment a real session would offer it: one PreToolUse call
    per command or path, then the Stop event with all of them together. A
    gate firing there is the answer, not a failure, so it does not change the
    exit status.

    See https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md.
    """
    root = _hook_find_repo_root(Path.cwd())
    if root is None:
        raise click.ClickException("Not inside a Git repository.")
    if repo_only and guardrail_file_option is not None:
        raise click.UsageError("--repo-only and --guardrail-file cannot be combined.")

    if guardrail_file_option is not None:
        if not guardrail_file_option.is_file():
            raise click.ClickException(
                f"No guardrail file at {guardrail_file_option}. `otari guardrails generate` starts one."
            )
        files = [GuardrailFile(guardrail_file_option, _guardrail_file_origin(guardrail_file_option, root))]
    else:
        files = _hook_guardrail_files(root, repo_only=repo_only)
        if not files:
            where = "" if repo_only else f", and nothing in {GuardrailOrigin.USER.directory}"
            raise click.ClickException(
                _guardrail_moved_notice(root)
                or (
                    f"No guardrail in {root}: no {GUARDRAIL_FILE}, nothing under {GUARDRAIL_DIR}/{where}. "
                    "`otari hook setup` starts one."
                )
            )

    try:
        guardrail = _hook_load_guardrail(files, root)
    except (GuardrailReadError, PolicyError) as exc:
        raise click.ClickException(str(exc)) from exc
    target = guardrail.name if guardrail_file_option is None else str(guardrail_file_option)
    spec = guardrail.spec
    origins = guardrail.origins
    # A user-level gate is written for every repo, so a glob matching nothing here is not a finding;
    # `--guardrail-file` asserts the files should match here.
    tree_gate_ids = (
        None
        if guardrail_file_option is not None
        else {gate_id for gate_id, origin in origins.items() if origin is GuardrailOrigin.REPO}
    )
    findings = validate_policy(
        spec,
        judge_gate_limit=max_judges,
        verifier_gate_limit=_HOOK_CHECK_MAX_GATES_PER_RUN,
        probe_verifier=lambda gate: _guardrails_probe_verifier(root, gate.verifier, origins[gate.id]),
        repo_files=_hook_repo_files(root),
        tree_gate_ids=tree_gate_ids,
    )
    declared = "" if spec.policy_id == guardrail.name else f" {spec.policy_id},"
    composed = f" composed from {len(files)} files," if len(files) > 1 else ""
    click.echo(f"{target}:{declared}{composed} {len(spec.gates)} gate(s), schema {spec.schema_version}.")
    if GuardrailOrigin.USER in origins.values():
        for origin in GuardrailOrigin:
            gate_ids = [gate.id for gate in spec.gates if origins[gate.id] is origin]
            if gate_ids:
                click.echo(f"  from {origin.directory}: {', '.join(gate_ids)}")
    for finding in findings:
        in_file = spec.gate_sources.get(finding.gate_id or "")
        where = f"{finding.gate_id}{f' ({in_file})' if in_file else ''}: " if finding.gate_id is not None else ""
        code = f"[{finding.code.value}]" if finding.code is not None else ""
        if finding.accepted:
            click.echo(f"  accepted{code}: {where}{finding.message}")
        else:
            click.secho(
                f"  {finding.severity}{code}: {where}{finding.message}",
                fg="red" if finding.severity == "error" else "yellow",
            )
    errors = sum(1 for finding in findings if finding.severity == "error")
    accepted = sum(1 for finding in findings if finding.accepted)
    warnings = len(findings) - errors - accepted
    accepted_count = f", {accepted} accepted" if accepted else ""
    click.echo(f"{errors} error(s), {warnings} warning(s){accepted_count}.")

    for command in dry_run_commands:
        _guardrails_dry_run(
            spec,
            _DryRunMoment(
                heading=f"PreToolUse, Bash: {command}",
                paths=[],
                path_source="pre_tool_use.command",
                commands=[command],
                command_scope="call",
            ),
            judge_gate_limit=max_judges,
        )
    checks_reads = _policy_checks_reads(spec)
    dry_run_targets = [_guardrails_repo_relative(root, path) for path in dry_run_paths]
    for edit_target, working_tree in dry_run_targets:
        _guardrails_dry_run(
            spec,
            _DryRunMoment(
                heading=f"PreToolUse, Edit/Write: {edit_target}",
                paths=[edit_target],
                path_source="pre_tool_use.edit_target",
                commands=[],
                command_scope="call",
            ),
            judge_gate_limit=max_judges,
        )
        if checks_reads:
            _guardrails_dry_run(
                spec,
                _DryRunMoment(
                    heading=f"PreToolUse, Read: {edit_target}",
                    paths=[edit_target],
                    path_source="pre_tool_use.read_target",
                    commands=[],
                    command_scope="call",
                ),
                judge_gate_limit=max_judges,
            )
    if dry_run_commands or dry_run_paths:
        _guardrails_dry_run(
            spec,
            _DryRunMoment(
                heading=(
                    f"Stop, the finished turn: {len(dry_run_targets)} changed path(s), "
                    f"{len(dry_run_commands)} command(s)"
                ),
                paths=[working_tree for _edit_target, working_tree in dry_run_targets],
                path_source="stop.working_tree",
                commands=list(dry_run_commands),
                command_scope="session",
            ),
            judge_gate_limit=max_judges,
        )

    if errors or (strict and warnings):
        raise SystemExit(1)


class _CheckedGateType(Enum):
    JUDGE = "judge"
    PATH = "path"
    VERIFIER = "verifier"


_CANNOT_RUN = "cannot run"

_CHECK_LABEL_WIDTH = max(
    len(_CANNOT_RUN), *(len(outcome.value) for outcome in Outcome if outcome is not Outcome.NOT_APPLICABLE)
)

# Every Git call reads local objects, so this bounds a stuck process rather than a slow one.
_GUARDRAILS_GIT_TIMEOUT_SECONDS = 30


def _parse_checked_types(
    ctx: click.Context, param: click.Parameter, value: tuple[str, ...]
) -> frozenset[_CheckedGateType]:
    return frozenset(_CheckedGateType(name) for name in value) or frozenset(_CheckedGateType)


def _parse_revision(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    if value is not None and value.startswith("-"):
        raise click.BadParameter(f"must name a commit, not an option (got {value!r}).")
    return value


def _guardrails_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # noqa: S603 - fixed program, no shell, explicit cwd
            ["git", *args],
            cwd=repo_root,
            env=_git_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GUARDRAILS_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise click.ClickException(f"`git {args[0]}` could not run ({exc}).") from exc


def _guardrails_commit(repo_root: Path, revision: str, option: str) -> str:
    result = _guardrails_git(repo_root, "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}")
    if result.returncode != 0:
        raise click.ClickException(f"{option} {revision!r} names no commit in {repo_root}.")
    return result.stdout.strip()


def _guardrails_check_range(repo_root: Path, base: str, head: str | None) -> _DiffRange:
    """The change starts at the merge base, so a commit that reached `base` after the branch left it
    is not part of it.
    """
    head_commit = None if head is None else _guardrails_commit(repo_root, head, "--head")
    base_commit = _guardrails_commit(repo_root, base, "--base")
    result = _guardrails_git(repo_root, "merge-base", base_commit, head_commit or "HEAD")
    if result.returncode != 0:
        raise click.ClickException(
            f"--base {base!r} shares no history with {head or 'HEAD'} in this clone. "
            "Fetch the history both share, which a CI checkout needs in full."
        )
    return _DiffRange(result.stdout.strip(), head_commit)


def _guardrails_changed_paths(repo_root: Path, diff_range: _DiffRange) -> list[str]:
    """A rename counts as both of its paths, so a gate over either one sees it."""
    result = _guardrails_git(repo_root, "diff", "--name-only", "--no-renames", "-z", *diff_range.git_diff_args())
    if result.returncode != 0:
        raise click.ClickException(f"Could not list the changed paths: {result.stderr.strip()[:500]}")
    paths = [path for path in result.stdout.split("\0") if path]
    if diff_range.head is None:
        untracked = _hook_untracked_paths(repo_root)
        if untracked is None:
            raise click.ClickException(f"Could not list the untracked files in {repo_root}.")
        paths.extend(untracked)
    return list(dict.fromkeys(paths))


def _echo_check_result(gate: GateSpec, result: GateResult, unable_reason: str | None = None) -> None:
    label = _CANNOT_RUN if unable_reason is not None else result.outcome.value
    color = None
    if unable_reason is not None:
        color = "yellow"
    elif result.outcome is not Outcome.PASS:
        color = "red" if gate.enforcement == "required" else "yellow"
    click.secho(
        f"  {label:<{_CHECK_LABEL_WIDTH}}  {gate.id} ({gate.type}, {gate.enforcement}){_declared_in(result)}",
        fg=color,
    )
    indent = " " * (_CHECK_LABEL_WIDTH + 4)
    if unable_reason is not None:
        click.echo(f"{indent}{unable_reason}")
    elif result.outcome is not Outcome.PASS:
        click.echo(f"{indent}{result.message}")
        for line in (result.detail or "").splitlines():
            click.echo(f"{indent}  {line}")


def _echo_check_report(
    spec: PolicySpec, results: tuple[GateResult, ...], gate_types: frozenset[_CheckedGateType], head: str | None
) -> bool:
    """A gate that cannot run against this change is reported as such and never counts as a failure."""
    selected = {gate_type.value for gate_type in gate_types}
    lists_command_gates = gate_types == frozenset(_CheckedGateType)
    results_by_id = {result.gate_id: result for result in results}
    failed_required: list[str] = []
    failed_advisory: list[str] = []
    not_applicable = 0
    unable: list[str] = []
    for gate in spec.gates:
        if isinstance(gate, CommandGate | CommandIfChangedGate):
            if lists_command_gates:
                unable.append(gate.id)
            continue
        if gate.type not in selected:
            continue
        result = results_by_id[gate.id]
        if isinstance(gate, VerifierGate) and head is not None:
            _echo_check_result(gate, result, "A verifier inspects the working tree, and --head names a commit.")
            continue
        if result.outcome is Outcome.NOT_APPLICABLE:
            not_applicable += 1
            continue
        _echo_check_result(gate, result)
        if result.outcome.is_blocking:
            (failed_required if gate.enforcement == "required" else failed_advisory).append(gate.id)

    if not_applicable:
        click.echo(f"  {not_applicable} gate(s) do not apply to this change.")
    if unable:
        click.echo(
            f"  {len(unable)} command or command_if_changed gate(s) cannot run against a change, "
            f"which carries no commands: {', '.join(unable)}."
        )
    click.echo()
    click.echo(
        f"{len(failed_required)} required gate(s) did not pass, {len(failed_advisory)} advisory gate(s) did not pass."
    )
    return bool(failed_required)


@guardrails.command(name="check")
@click.option(
    "--base",
    default="HEAD",
    show_default=True,
    callback=_parse_revision,
    help="Check the change since this commit, measured from where the checked commit left it.",
)
@click.option(
    "--head",
    default=None,
    callback=_parse_revision,
    help=(
        "Check the change up to this commit, read from Git alone, instead of up to the working tree. "
        "Verifier gates inspect the working tree, so they cannot run with it."
    ),
)
@click.option(
    "--type",
    "gate_types",
    type=click.Choice([gate_type.value for gate_type in _CheckedGateType]),
    multiple=True,
    callback=_parse_checked_types,
    help=(
        "Run only gates of this type. Repeatable. Defaults to every type a change can run, "
        "and then also lists the command gates that cannot run."
    ),
)
@click.option(
    "--guardrails-from",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help=(
        "Read the guardrail files and verifier scripts from this checkout instead of the one being checked, "
        "so a change cannot alter the gates that check it."
    ),
)
@click.option(
    "--judge-model",
    envvar="OTARI_HOOK_JUDGE_MODEL",
    default=None,
    help=(
        f"Model a judge gate's call uses. Defaults to {_HOOK_JUDGE_DEFAULT_MODEL!r} for claude, "
        f"{_HOOK_PI_JUDGE_DEFAULT_MODEL!r} through Otari for pi (billed to the pi-otari extension's Otari key), "
        "and Codex's own default for codex."
    ),
)
@click.option(
    "--judge-cli",
    envvar="OTARI_HOOK_JUDGE_CLI",
    default=None,
    callback=_parse_judge_cli,
    help=(
        "Comma-separated, ordered judge CLI backends to try (claude, codex, pi). "
        "A gate's own judge_cli overrides this. Defaults to claude."
    ),
)
@_max_judges_option
def guardrails_check(
    base: str,
    head: str | None,
    gate_types: frozenset[_CheckedGateType],
    guardrails_from: Path | None,
    judge_model: str | None,
    judge_cli: tuple[str, ...] | None,
    max_judges: int,
) -> None:
    """Run this repo's gates against a change, the way a CI job checks a pull request.

    The change runs from where the checked commit left `--base` to `--head`.
    Without `--head` it runs to the working tree.
    Every gate sees the paths it touches as `stop.working_tree` evidence.

    `path` and `verifier` gates run, and a `required` one that does not pass exits 1.
    A verifier runs with the checked repo as its working directory, so it inspects the change.
    `judge` gates run where a judge CLI is installed and signed in.
    They are advisory, so a finding never changes the exit status.
    `command` and `command_if_changed` gates read the commands a session ran.
    A change carries no commands, so they are reported as unable to run.

    It reads the repo's own guardrail only.
    The files in `~/.otari/` belong to one person, and a check reads the same on every machine.

    See https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md.
    """
    root = _hook_find_repo_root(Path.cwd())
    if root is None:
        raise click.ClickException("Not inside a Git repository.")
    narrowed = gate_types != frozenset(_CheckedGateType)
    if head is not None and narrowed and _CheckedGateType.VERIFIER in gate_types:
        raise click.UsageError("--type verifier cannot run with --head, because a verifier inspects the working tree.")

    guardrail_root = guardrails_from.resolve() if guardrails_from is not None else root
    files = [GuardrailFile(path, GuardrailOrigin.REPO) for path in _hook_discover_guardrail_files(guardrail_root)]
    if not files:
        raise click.ClickException(
            _guardrail_moved_notice(guardrail_root)
            or f"No guardrail in {guardrail_root}: no {GUARDRAIL_FILE}, nothing under {GUARDRAIL_DIR}/."
        )
    try:
        guardrail = _hook_load_guardrail(files, guardrail_root)
    except (GuardrailReadError, PolicyError) as exc:
        raise click.ClickException(str(exc)) from exc
    spec = guardrail.spec

    diff_range = _guardrails_check_range(root, base, head)
    paths = _guardrails_changed_paths(root, diff_range)
    judge_results = None
    if _CheckedGateType.JUDGE in gate_types:
        judge_results = _hook_collect_judge_verdicts(
            spec,
            _JudgedChange(repo_root=root, changed_paths=paths, diff_range=diff_range),
            _JudgeSettings(model=judge_model, cli_override=judge_cli, max_gates=max_judges),
        )
    check_results = None
    if _CheckedGateType.VERIFIER in gate_types and head is None:
        check_results = _hook_collect_check_verdicts(
            spec, root, paths, _verifier_scopes(guardrail.origins, guardrail_root)
        )
    try:
        check = check_policy(
            spec,
            paths=paths,
            commands=[],
            path_source="stop.working_tree",
            judge_results=judge_results,
            check_results=check_results,
        )
    except PolicyCheckError as exc:
        raise click.ClickException(str(exc)) from exc

    source = "" if guardrails_from is None else f" from {guardrails_from}"
    click.echo(f"{guardrail.name}{source}: {len(spec.gates)} gate(s), schema {spec.schema_version}.")
    click.echo(
        f"{len(paths)} changed path(s) since {base} (merge base {diff_range.base[:12]}), "
        f"up to {head or 'the working tree'}."
    )
    click.echo()
    if _echo_check_report(spec, check.results, gate_types, head):
        raise SystemExit(1)
