"""`otari hook`, `otari hook setup` and the `otari guardrails` group: the agent-side half of Agent Guardrails.

Reads one hook payload from a supported coding agent, collects the evidence it
names, composes the repository's own guardrail files, evaluates them in
process and answers in the harness's own exit-code protocol. No server and no
credential are involved. See cli/docs/agent-guardrails.md.
"""

import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

import click

from otari_agent.domain.check import _MAX_COMMAND_COMPARISONS, _MAX_COMMAND_WORK, PolicyCheckError, check_policy
from otari_agent.domain.definitions import GateDefinition, bounded, definition_digest
from otari_agent.domain.evaluators import (
    matched_changed_paths,
    strip_heredoc_bodies,
    tokenize_commands,
    tokenize_phrases,
)
from otari_agent.domain.policy import (
    PolicyError,
    PolicyFile,
    compose_policy,
    parse_policy_file,
)
from otari_agent.domain.types import (
    CheckVerdict,
    CommandGate,
    CommandIfChangedGate,
    EvidenceScope,
    GateResult,
    JudgeGate,
    JudgeVerdict,
    Outcome,
    PolicySpec,
    RunsAt,
    VerifierGate,
    by_priority,
)
from otari_agent.report import CheckReport, GateReport, ModelUsage, enqueue, reports_content
from otari_agent.task_context import report_task

# What a judge or verifier gate's caller-observed outcome may be
# (domain.types.JudgeVerdict.outcome); the gate runners produce it as a plain
# string and the verdicts they build are typed.
_VerdictOutcome = Literal["pass", "fail", "error"]

# Claude Code's own edit tools and the tool_input field naming their target.
_HOOK_EDIT_TOOL_PATH_FIELDS = {"Edit": "file_path", "Write": "file_path", "NotebookEdit": "notebook_path"}

# Claude Code's whole-file read tool and the tool_input field naming its
# target. Deliberately only Read: Grep and Glob return matching lines and file
# names rather than whole contents, and reading one line through a narrow
# pattern is the mitigation a secret gate's own message should recommend, so
# gating them would refuse the workaround. Codex has no entry here because it
# has no read tool: its reads go through the shell, where they are already
# `pre_tool_use.command` evidence.
_HOOK_READ_TOOL_PATH_FIELDS = {"Read": "file_path"}

# Claude Code's shell tool and the tool_input field naming the command it is
# about to run. A PreToolUse call for this tool is the only evidence a
# command gate gets before the command runs; see cli/docs/agent-guardrails.md.
_HOOK_COMMAND_TOOL_FIELDS = {"Bash": "command"}

# Codex hook-dispatches its own shell tool under the same canonical name
# Claude Code uses ("Bash"; confirmed against openai/codex's own
# HookToolName), plus, once a turn runs through Code Mode, "code_mode_exec":
# a freeform JS snippet that can wrap any number of tools.exec_command()/
# tools.apply_patch() calls rather than naming a single command ("exec" is
# also accepted, in case a build reports the pre-canonicalization name). That
# whole snippet is kept as "the command" here rather than parsed apart: a
# forbidden phrase a command gate looks for still matches wherever it
# appears in it, and Code Mode's own PreToolUse dispatch is not complete yet
# (openai/codex#23411), so there is no reliable per-argument shape to parse
# even if it were worth the fragility.
_HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS = {
    "claude-code": _HOOK_COMMAND_TOOL_FIELDS,
    "codex": {"Bash": "command", "code_mode_exec": "command", "exec": "command"},
    # pi's own lowercase built-in tool names, with pi-native tool_input.
    "pi": {"bash": "command"},
}

# pi's edit/write/read tools name their target in `path` (absolute, or
# relative to cwd). The pi-otari extension forwards pi's own tool_input
# unchanged, so these are keyed by pi's lowercase tool names.
_PI_EDIT_TOOL_PATH_FIELDS = {"edit": "path", "write": "path"}
_PI_READ_TOOL_PATH_FIELDS = {"read": "path"}


# The Unicode spaces pi rewrites to a plain space in a tool's path (pi-coding-agent's utils/paths.ts).
_PI_PATH_UNICODE_SPACES = re.compile("[\u00a0\u2000-\u200a\u202f\u205f\u3000]")
# A shell-style drive path (`/c/...`, `/mnt/c/...`, `/cygdrive/c/...`) pi opens as `C:\...` on Windows.
_PI_WINDOWS_SHELL_PATH = re.compile(r"/(?:mnt/|cygdrive/)?([a-z])(?:/(.*))?", re.IGNORECASE | re.DOTALL)


def _hook_pi_normalize_path(target: Any, harness: str) -> Any:
    """The path pi's read, edit and write tools actually open, so a gate sees that and not the alias.

    Mirrors pi's own `normalizePath` (pi-coding-agent's utils/paths.ts): Unicode spaces become plain
    spaces, one leading `@` is stripped (so `@.env` opens `.env`), on Windows a shell-style drive path
    becomes a drive path, `~`, `~/...` and on Windows `~\\...` expand to the home directory, and a
    `file://` URL with no host or a local one becomes its path. `~name` is left alone, as pi leaves
    it, and an expansion that fails keeps the original so the hook fails open.
    """
    if harness != "pi" or not isinstance(target, str):
        return target
    path = _PI_PATH_UNICODE_SPACES.sub(" ", target)
    path = path.removeprefix("@")
    if sys.platform == "win32" and path.startswith("/") and not path.startswith("//") and "\\" not in path:
        drive = _PI_WINDOWS_SHELL_PATH.fullmatch(path)
        if drive is not None:
            path = f"{drive.group(1).upper()}:\\{(drive.group(2) or '').replace('/', '\\')}"
    if path == "~" or path.startswith("~/") or (sys.platform == "win32" and path.startswith("~\\")):
        try:
            home = Path.home()
        except RuntimeError:
            return target
        return str(home if path == "~" else home / path[2:])
    if path.startswith("file://"):
        parsed = urllib.parse.urlparse(path)
        # A URL's host is case-insensitive; Node's fileURLToPath, which pi uses, accepts any spelling of
        # localhost as local.
        if parsed.netloc.lower() in ("", "localhost"):
            return urllib.request.url2pathname(parsed.path)
    return path


# Codex's own edit tool, sharing Claude Code's apply_patch envelope
# convention: unlike Edit/Write, tool_input carries no bare file_path;
# "command" holds the whole patch text, and the path(s) it touches are named
# on the envelope's own header lines instead (_hook_extract_patch_paths).
_CODEX_PATCH_TOOL_NAME = "apply_patch"
# A rename is its own two-line shape, not a fourth header verb: "*** Update
# File: <old path>" immediately followed by "*** Move to: <new path>",
# neither one alone naming where the file ends up.
_PATCH_HEADER_RE = re.compile(r"^\*\*\* (?:(?:Add|Update|Delete) File|Move to): (.+)$", re.MULTILINE)


def _hook_evidence_paths(target: str, repo: Path, root: Path) -> list[str]:
    """Repo-relative spellings of a tool's declared target: the name asked for, and the file reached.

    Two candidates, because a symlink makes those different questions and a
    gate needs both answered.

    The lexical spelling is what a policy author wrote a glob against: `.env`
    is `.env` whatever it points at. Resolving first, and only, is what let a
    `.env` symlinked outside the repo escape every glob naming it, since the
    resolved path then sits outside the root and the whole check was
    abandoned. That is the ordinary layout where a checkout's `.env` points at
    a shared or home secrets file, so it failed open in exactly the case the
    rule was written for (CWE-59).

    The resolved spelling catches the other direction, which the lexical one
    cannot: an innocuous name aliased to a real secret.

    Either may land outside the repo, and one that does is dropped rather than
    abandoning the collection: a policy can only name paths inside the repo,
    but the other spelling is often still nameable. An empty list means
    neither was, and there is genuinely nothing for a gate to match.

    as_posix() throughout (via `_guardrails_relative_to`), not str(): a
    forbidden glob is a repo-relative POSIX path and the evaluator splits it
    on "/", so a WindowsPath's native "docs\\foo.md" spelling matches
    nothing, and that failure is silent and open too.
    """
    requested = Path(target)
    # normpath, not resolve: it collapses "." and ".." lexically, which is what
    # keeps a link's own name intact. Anchored to `repo`, the call's own
    # working directory, so a relative target does not silently resolve
    # against this process's cwd instead.
    lexical = Path(os.path.normpath(requested if requested.is_absolute() else repo / requested))
    candidates = [
        relative
        for candidate in (lexical, lexical.resolve())
        if (relative := _guardrails_relative_to(candidate, root)) is not None
    ]
    return list(dict.fromkeys(candidates))


def _hook_extract_patch_paths(patch_text: str) -> list[str]:
    """Target path(s) named in an apply_patch envelope's own header lines.

    One apply_patch call can touch several files, each named on its own
    "*** Add/Update/Delete File: <path>" header line; order-preserving and
    de-duplicated, since a policy gate cares about the set of touched paths,
    not how many headers happened to name each one. A rename's own "*** Move
    to: <path>" line is matched too, alongside the "Update File:" line naming
    its old path that always precedes one: both the vacated and the landed-on
    path are evidence a path gate could care about, and reporting
    only one would silently miss whichever gate is scoped to the other.
    """
    seen: dict[str, None] = {}
    for match in _PATCH_HEADER_RE.finditer(patch_text):
        path = match.group(1).strip()
        if path:
            seen[path] = None
    return list(seen)


# Mirror otari_agent.domain.check's own _MAX_COMMANDS/_MAX_TOTAL_COMMAND_CHARS.
# A Stop event submits every Bash command the whole session ran, not the single
# command a PreToolUse call would carry, so reaching this aggregate is a real
# outcome of a long session with several long commands. Left unbounded, the
# evaluator raises on the whole check, and that failure is total: it takes every
# gate in the policy with it, path included, not just the command-evidence ones.
_HOOK_MAX_COMMANDS = 10_000
_HOOK_MAX_TOTAL_COMMAND_CHARS = 2_000_000
_HOOK_MAX_RAW_COMMAND_CHARS = 8_000_000


def _bound_commands_for_submission(
    commands: Iterable[str], phrases: tuple[str, ...], report_notice: Callable[[str], None]
) -> list[str] | None:
    """Keep submitted command evidence within the evaluator's bounds,
    or submit no command evidence at all rather than an arbitrary subset of it.

    Dropping whole commands loses each one entirely: which commands survive is
    an accident of chronological order with no relationship to which one a gate
    actually cared about. A dropped forbidden command would read as a false
    pass; a dropped required one would read as a false fail. Evidence the
    caller could not submit in full is None, the same principle
    `evaluators.py`'s own module docstring already states for a missing
    evidence list altogether: a required `command`/`command_if_changed` gate
    then resolves `unknown` and blocks, rather than risking either outcome on
    data known to be incomplete.

    Consume pieces lazily so the aggregate limits also bound piece generation.
    """
    bounded_commands: list[str] = []
    total_chars = 0
    for command in commands:
        if len(bounded_commands) == _HOOK_MAX_COMMANDS:
            report_notice(
                f"session command evidence exceeds the {_HOOK_MAX_COMMANDS:,} command limit; "
                "submitting no command evidence rather than an arbitrary subset of it."
            )
            return None
        total_chars += len(command)
        if total_chars > _HOOK_MAX_TOTAL_COMMAND_CHARS:
            report_notice(
                f"session command evidence exceeds the {_HOOK_MAX_TOTAL_COMMAND_CHARS:,} character limit; "
                "submitting no command evidence rather than an arbitrary subset of it."
            )
            return None
        bounded_commands.append(command)

    if phrases:
        distinct_commands = tuple(dict.fromkeys(bounded_commands))
        comparisons = len(phrases) * len(distinct_commands)
        if comparisons > _MAX_COMMAND_COMPARISONS:
            report_notice(
                f"session command evidence requires {comparisons:,} phrase/command comparisons, over the "
                f"{_MAX_COMMAND_COMPARISONS:,} limit; submitting no command evidence."
            )
            return None

        phrase_cache = tokenize_phrases(tuple(dict.fromkeys(phrases)))
        total_phrase_tokens = sum(len(phrase_cache[phrase]) for phrase in phrases)
        segment_cache = tokenize_commands(distinct_commands)
        total_command_tokens = sum(len(segment) for segments in segment_cache.values() for segment in segments)
        work = total_phrase_tokens * total_command_tokens
        if work > _MAX_COMMAND_WORK:
            report_notice(
                f"session command evidence requires an estimated {work:,} command match operations, over the "
                f"{_MAX_COMMAND_WORK:,} limit; submitting no command evidence."
            )
            return None

    return bounded_commands


def _hook_command_phrases(spec: PolicySpec) -> tuple[str, ...]:
    """Every command phrase, counted once per gate that matches it."""
    phrases: list[str] = []
    for gate in spec.gates:
        if isinstance(gate, CommandGate):
            phrases.extend(gate.forbidden)
        elif isinstance(gate, CommandIfChangedGate):
            phrases.extend(gate.require)
    return tuple(phrases)


def _prepare_hook_commands(
    commands: list[str], spec: PolicySpec, *, report_notice: Callable[[str], None] | None = None
) -> list[str] | None:
    """Command evidence to submit, or None when it cannot be submitted in full."""
    if report_notice is None:
        report_notice = _hook_not_enforcing
    if sum(len(command) for command in commands) > _HOOK_MAX_RAW_COMMAND_CHARS:
        report_notice(
            f"session command evidence exceeds the {_HOOK_MAX_RAW_COMMAND_CHARS:,} raw character limit; "
            "submitting no command evidence rather than an arbitrary subset of it."
        )
        return None
    stripped = [strip_heredoc_bodies(command) for command in commands]
    return _bound_commands_for_submission(stripped, _hook_command_phrases(spec), report_notice)


def _hook_find_repo_root(start: Path) -> Path | None:
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


# The one dot-directory this tool asks a repository for, organized inside the
# way `.github/`, `.vscode/` and `.circleci/` are. Any script a `verifier`
# gate names lives under `verifiers/`, a sibling of whichever guardrail shape
# is in use rather than something inside it.
#
# Two shapes, and neither is the older one: `guardrails.yml` when one file
# says it all, `guardrails/` when it is worth splitting by concern. A repo can
# have both, which is what an ordinary "this got long, split the rest out"
# looks like partway through; the file composes first.
GUARDRAIL_FILE = ".otari/guardrails.yml"
GUARDRAIL_DIR = ".otari/guardrails"

# The only directory, relative to the home directory, that a user-level
# verifier gate may run a script from.
USER_VERIFIER_DIR = ".otari/verifiers"

# Both spellings, because the one a file happens to carry is not worth a
# silently ignored guardrail.
_GUARDRAIL_SUFFIXES = frozenset({".yml", ".yaml"})

# Where a guardrail lived before it moved under `.otari/`. Nothing reads it,
# and the only thing this name is for is saying so: a repo still carrying one
# has no guardrail this build can find, so every gate in it, `required` ones
# included, has stopped being enforced. That is the one state worth a message
# on every hook event, because it is silent otherwise and looks exactly like a
# repo that passes every check.
_MOVED_GUARDRAIL_FILE = ".otari-guardrails.yml"


def _hook_not_enforcing(message: str) -> None:
    """Report, visibly, that this event left some or all gates unenforced, and leave the turn unblocked.

    stderr alone will not do it. Claude Code surfaces a non-blocking hook's
    stderr in its own debug log and nowhere else, never in the transcript and
    never to the model (the advisory-warning tail at the end of `hook` records
    the same finding), so a guardrail that has quietly stopped running would
    announce itself only to whoever thinks to turn on debug output. That is
    the one state this must not be quiet about, because a session with no
    enforcement looks exactly like a session that passed every check.

    Both channels, not one: stdout's `systemMessage` is what a person sees,
    and the stderr line is what a CI log or `--debug` transcript keeps.
    Neither reaches the model, which is right here: a guardrail that stopped
    running is the operator's problem to fix, not the turn's.
    """
    click.echo(f"otari hook: {message}", err=True)
    click.echo(json.dumps({"systemMessage": f"otari hook: {message}"}))


def _failing_summary(failing: list[dict[str, Any]]) -> str:
    """One indented line per failing gate, for both the human and the model channel.

    `[x]` marks a required gate and `[!]` an advisory one, so a reader sees at
    a glance which line is the one that blocked.

    `detail` carries the specific "why" behind `message`'s generic, fixed
    policy text (a judge gate's own model reasoning, a path gate's matched
    paths, ...); without it, every gate of the same id shows the exact same
    static line no matter what a judge model actually found. Bounded at 500
    characters the way this command's other error details are, since
    `reasoning` itself can run to _HOOK_MAX_JUDGE_REASONING_LENGTH (4,096),
    far too long for one line.

    `source` is set only where the guardrail was composed from more than one
    file, which is exactly when naming the file saves a reader from hunting
    for which one to edit. A single-file repo would only be told what it
    already knows.

    `.get()`, not `[...]`: a field added to the gate dicts the caller builds
    but missed here must not raise KeyError outside that caller's fail-open
    protection and surface as a traceback in place of the message this
    command promises.
    """
    return "\n".join(
        f"  [{'x' if gate.get('enforcement') == 'required' else '!'}] "
        f"{gate.get('gate_id', '?')}: {gate.get('message', '(no message)')}"
        + (f" ({str(gate['detail'])[:500]})" if gate.get("detail") else "")
        + (f" [{gate['source']}]" if gate.get("source") else "")
        for gate in failing
    )


def _guardrail_moved_notice(root: Path) -> str | None:
    """The "your guardrail is not running" line for a repo still on the old path, or None."""
    if not (root / _MOVED_GUARDRAIL_FILE).is_file():
        return None
    return (
        f"{_MOVED_GUARDRAIL_FILE} is not read any more and no gate in it is being enforced. "
        f"Move it to {GUARDRAIL_FILE}, or split it into {GUARDRAIL_DIR}/."
    )


class GuardrailOrigin(Enum):
    """Who owns a guardrail file, with the directory the owner keeps it in and the prefix on the owner's gate IDs."""

    REPO = (".otari/", "")
    USER = ("~/.otari/", "user:")

    def __init__(self, directory: str, gate_id_prefix: str) -> None:
        self.directory = directory
        self.gate_id_prefix = gate_id_prefix


class GuardrailFile(NamedTuple):
    """One discovered guardrail file and who owns it."""

    path: Path
    origin: GuardrailOrigin


def _hook_discover_guardrail_files(root: Path) -> list[Path]:
    """Every guardrail file under `root`'s `.otari/`, in the order they compose.

    `.otari/guardrails.yml` first where it exists, then every `.yml`/`.yaml`
    under `.otari/guardrails/`, ordered by `root`-relative path. The file first
    is the least surprising for a repo splitting a guardrail it already had,
    and the order is only ever a tiebreak: `priority` on a gate is what
    decides which judge and verifier gates survive a capped run
    (`domain.types.by_priority`), so nothing here is load-bearing beyond
    being stable.

    The scan is recursive, so gates can be grouped by concern
    (`architecture/repository-pattern.yml`). Nothing has to be excluded from
    it: a verifier script lives under `.otari/verifiers/`, outside the scanned
    root entirely, so there is no non-guardrail file down there to mistake for
    one. `Path.glob` does not descend through a symlinked directory, so the
    scan cannot be walked out of the repo either.
    """
    files: list[Path] = []
    single = root / GUARDRAIL_FILE
    if single.is_file():
        files.append(single)
    directory = root / GUARDRAIL_DIR
    if directory.is_dir():
        files.extend(
            sorted(
                (path for path in directory.glob("**/*") if path.suffix in _GUARDRAIL_SUFFIXES and path.is_file()),
                key=lambda path: path.relative_to(root).as_posix(),
            )
        )
    return files


def _hook_guardrail_files(root: Path, *, repo_only: bool = False) -> list[GuardrailFile]:
    """Every guardrail file the hook composes in this repo: the repo's own, then the user's in `~/.otari/`.

    A repo file that links to one of the user's files is read once, as the user's, so the repo cannot turn it off.
    A repo checked out at the home directory owns `~/.otari/`, so its files are the repo's.
    `repo_only` returns the repo's own files alone, for a person turning their own rules off in this one repo.
    The user's files are still discovered, because a repo file that links to one is theirs and goes with them.
    """
    repo_paths = _hook_discover_guardrail_files(root)
    try:
        home = Path.home()
        home_is_repo = home.resolve() == root.resolve()
    except (OSError, RuntimeError):
        # A home directory that cannot be found or resolved holds no user-level guardrail.
        home_is_repo = True
    user_paths = [] if home_is_repo else _hook_discover_guardrail_files(home)
    user_targets = {path.resolve() for path in user_paths}
    repo_files = [
        GuardrailFile(path, GuardrailOrigin.REPO) for path in repo_paths if path.resolve() not in user_targets
    ]
    if repo_only:
        return repo_files
    return [*repo_files, *(GuardrailFile(path, GuardrailOrigin.USER) for path in user_paths)]


def _guardrail_file_origin(path: Path, root: Path) -> GuardrailOrigin:
    """Who owns the guardrail file at `path`: the user for a file the hook reads from `~/.otari/`, else the repo."""
    try:
        resolved = path.resolve()
        home = Path.home()
        user_file = (home / GUARDRAIL_FILE).resolve()
        user_dir = (home / GUARDRAIL_DIR).resolve()
    except (OSError, RuntimeError):
        return GuardrailOrigin.REPO
    if resolved.is_relative_to(root.resolve()):
        return GuardrailOrigin.REPO
    if resolved == user_file or resolved.is_relative_to(user_dir):
        return GuardrailOrigin.USER
    return GuardrailOrigin.REPO


def _guardrail_file_name(file: GuardrailFile, root: Path) -> str:
    """How a report names a guardrail file: repo-relative, or under `~/` for a user-level one."""
    if file.origin is GuardrailOrigin.USER:
        home = Path.home()
        relative = _guardrails_relative_to(file.path, home) or _guardrails_relative_to(
            file.path.resolve(), home.resolve()
        )
        if relative is not None:
            return f"~/{relative}"
    # A file outside the repo has no repo-relative spelling.
    return _guardrails_relative_to(file.path, root) or file.path.as_posix()


def _composed_guardrail_id(files: list[GuardrailFile], root: Path) -> str:
    """A name for the composed set, for a report that has to call it something.

    Where it came from, not an identity assembled out of the parts: each file
    keeps its own `policy.id`, and a composed set has no declared one. Which
    file a given gate came from travels per gate instead
    (`PolicySpec.gate_sources`), which is what a reader actually needs.

    One file is named as itself, since there is a real file to point at.
    """
    if len(files) == 1:
        return _guardrail_file_name(files[0], root)
    repo = [file for file in files if file.origin is GuardrailOrigin.REPO]
    parts: list[str] = []
    if len(repo) == 1:
        parts.append(_guardrail_file_name(repo[0], root))
    elif repo:
        parts.append(f"{GUARDRAIL_FILE} + {GUARDRAIL_DIR}/" if repo[0].path == root / GUARDRAIL_FILE else GUARDRAIL_DIR)
    if len(repo) < len(files):
        parts.append(GuardrailOrigin.USER.directory)
    return " + ".join(parts)


class GuardrailReadError(Exception):
    """A discovered guardrail file could not be read. The message names it.

    Its own type so a caller catches it beside `PolicyError` and phrases one
    outcome for "this repo's guardrail could not be loaded", whether the file
    was unreadable or its contents unparseable.
    """


def _read_guardrail_files(files: list[GuardrailFile], root: Path) -> list[PolicyFile]:
    """Read every discovered file, naming the one that fails.

    `is_file()` during discovery does not guarantee the read that follows
    succeeds (a race, a permissions change, a non-UTF-8 file), and
    `UnicodeDecodeError` does not name the file it was reading, so the path
    is put into the message here rather than left to the caller to guess.
    """
    sources: list[PolicyFile] = []
    for file in files:
        name = _guardrail_file_name(file, root)
        try:
            body = file.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise GuardrailReadError(f"could not read {name} ({exc})") from exc
        sources.append(PolicyFile(name=name, body=body, gate_id_prefix=file.origin.gate_id_prefix))
    return sources


def _compose_guardrail(sources: list[PolicyFile], policy_id: str) -> PolicySpec:
    """Parse one guardrail file, or compose several, into a single spec.

    One file goes through `parse_policy` rather than a one-element
    composition, so a repo with a single guardrail keeps reporting that
    file's own `policy.id` and gets no per-gate source it has no use for.
    """
    if len(sources) == 1:
        return parse_policy_file(sources[0])
    return compose_policy(sources, policy_id=policy_id)


def _hook_guardrail_spec(root: Path, *, repo_only: bool = False) -> PolicySpec | None:
    """The gates the hook enforces in this repo, the user's own included unless `repo_only`, or None when none load.

    It reports no load error, so it suits a caller that only reads the gates.
    When the combined set does not load, it returns the side the hook falls back to.
    """
    files = _hook_guardrail_files(root, repo_only=repo_only)
    if not files:
        return None
    try:
        return _hook_load_guardrail(files, root).spec
    except (GuardrailReadError, PolicyError):
        fallback = _hook_load_one_origin(files, root)
        return None if fallback is None else fallback[1].spec


class _LoadedGuardrail(NamedTuple):
    """A composed guardrail with the name a report calls it by and the owner of each gate, keyed by gate ID."""

    name: str
    sources: list[PolicyFile]
    spec: PolicySpec
    origins: Mapping[str, GuardrailOrigin]


def _hook_load_guardrail(files: list[GuardrailFile], root: Path) -> _LoadedGuardrail:
    """Read and compose `files`, or raise `GuardrailReadError` or `PolicyError` naming the file at fault."""
    name = _composed_guardrail_id(files, root)
    sources = _read_guardrail_files(files, root)
    spec = _compose_guardrail(sources, name)
    if len(files) == 1:
        origins = {gate.id: files[0].origin for gate in spec.gates}
    else:
        origin_by_source = {source.name: file.origin for file, source in zip(files, sources, strict=True)}
        origins = {gate.id: origin_by_source[spec.gate_sources[gate.id]] for gate in spec.gates}
    return _LoadedGuardrail(name, sources, spec, origins)


def _hook_load_one_origin(files: list[GuardrailFile], root: Path) -> tuple[GuardrailOrigin, _LoadedGuardrail] | None:
    """Load the user's files alone, or else the repo's files alone, and return the owner whose files loaded.

    Return None when neither side loads.
    The user's side comes first, so a broken repo file cannot turn off the user's own gates.
    """
    for origin in (GuardrailOrigin.USER, GuardrailOrigin.REPO):
        subset = [file for file in files if file.origin is origin]
        if not subset or len(subset) == len(files):
            continue
        try:
            return origin, _hook_load_guardrail(subset, root)
        except (GuardrailReadError, PolicyError):
            continue
    return None


def _hook_collect_changed_paths(repo_root: Path) -> list[str] | None:
    """Evidence for a `path` gate on a Stop event: what Git sees changed.

    Claude Code's Stop payload carries no file list of its own (unlike
    PreToolUse, whose tool_input already names a target), so a Stop-time
    path check has nothing to evaluate unless something goes and
    finds out what changed. Git status is that something: harness-agnostic
    (the same command regardless of which tool wrote the change, unlike
    parsing Claude Code's own transcript format) and ground truth for the
    working tree, including a change a `Bash` call made that no tool_input
    ever named. Specific to path: a future gate type collects its
    own evidence in its own way, not through this function.
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, explicit cwd
            ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",  # not the platform locale default, which is not always UTF-8
            errors="replace",  # a pathologically-named file's bytes need not be valid UTF-8 either
            timeout=10,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    # -z: NUL-delimited and never quotes or octal-escapes a path (unlike the
    # human-readable format, which renders a non-ASCII name like "café.txt"
    # as the escaped "caf\303\251.txt" and would report an untracked file
    # literally named "weird -> name.txt" as a rename by matching " -> " as
    # a substring of the one path it has, rather than the separator between
    # two). A rename or copy (status X or Y is 'R'/'C') is two consecutive
    # tokens, new path then old path, not one token with an arrow in it.
    tokens = result.stdout.split("\0")
    paths = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token:
            index += 1
            continue
        status, path = token[:2], token[3:]
        paths.append(path)
        index += 2 if ("R" in status or "C" in status) else 1
    return paths


# Claude Code's own wrapper around a hook's blocking stderr, written as the
# denied tool call's `tool_result` content: "{event}:{tool_name} hook error:
# [{hook_command}]: {stderr}". Both substrings, not just "hook error:" alone,
# because a *PostToolUse* hook can also fail this way and that call already
# executed; only a PreToolUse denial means the command never ran. This is
# Claude Code's own internal message shape, not a documented contract, so it
# is a best-effort signal: failing to recognize a denial (an unmatched
# format change) leaves the command in evidence rather than dropping it,
# which is the safer direction for a footgun-catcher to fail in.
_PRETOOLUSE_DENIAL_MARKERS = ("PreToolUse:", "hook error:")


def _tool_result_text(content: object) -> str:
    """Flatten a `tool_result` block's `content` to plain text, whichever shape it is.

    Anthropic's own API allows either a bare string or a list of content
    blocks; Claude Code's transcripts use the bare-string form for a hook
    denial specifically (confirmed against a real transcript), but nothing
    guarantees that stays true, so both are handled.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block["text"] for block in content if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return ""


def _hook_collect_transcript_commands(transcript_path: Path) -> list[str] | None:
    """Evidence for a `command`/`command_if_changed` gate on a Stop event.

    Claude Code's own Stop payload names no commands either, same as it
    names no changed files (see `_hook_collect_changed_paths`), but it does
    carry `transcript_path`: the session's own JSONL transcript on disk,
    one record per line. Each Bash call the session made is recorded as a
    `message.content[]` block with `type: "tool_use"`, `name: "Bash"`, and
    `input.command`; this walks every line collecting those, in the order
    they appear. A record with `isSidechain: true` (a subagent's own turn)
    is skipped: its commands are not commands this policy's own agent ran,
    even if Claude Code ever starts interleaving them into the same file
    (it does not today; a subagent transcript is its own file).

    A `Bash` call a `PreToolUse` hook denied is excluded: it is recorded in
    the transcript as a `tool_use` block like any other, whether or not it
    was allowed to run, and the transcript's only record of the denial is a
    later `tool_result` block naming the same `tool_use_id`, `is_error:
    true`, with content matching `_PRETOOLUSE_DENIAL_MARKERS`. Without this,
    a command a policy already blocked once at `PreToolUse` keeps failing
    every later `Stop` for the same, never-executed attempt, and worse for
    `command_if_changed`: a *denied* attempt at the required command would
    read as though it had run, satisfying a gate it never actually did.

    A command that ran before the session's *last* edit-tool call (`Edit`,
    `Write`, `NotebookEdit`) is excluded too, on the same reasoning applied
    to time instead of denial: `command_if_changed` reads "the required
    command is somewhere in this list" as "the required command validated
    the current working tree," which is only true of a command that ran
    after every edit. Otherwise `make lint` run once, followed by another
    edit with no re-run, would still read as satisfied at `Stop`. A denied
    edit is excluded from this ordering the same way a denied Bash call is
    excluded from evidence: it never touched the working tree, so it must
    not reset what "after the last edit" means.

    Only an edit tool moves that cutoff. A `Bash` call can write to the tree
    too, and the transcript never says which ones did, so a cutoff that
    guessed would cost more than the gap it closes: the command these gates
    require is frequently the writer itself (`scripts/generate_openapi.py`
    writes the spec its own gate asks for), and counting it would leave
    those gates unsatisfiable.

    Returns None only when the transcript itself cannot be read (missing,
    permissions, not a file): the same fail-open sentinel
    `_hook_collect_changed_paths` uses, so the caller can tell "collected,
    and there are none" (an empty list) apart from "could not collect at
    all". A single malformed line is skipped, not fatal, matching
    `claude_code_import.py`'s tolerance of the same file format.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    # tool_use_id is None for a block missing or misshaping its own id: kept
    # in the requested list regardless (never silently dropped for that),
    # just ineligible to ever match an entry in denied_ids.
    requested: list[tuple[str | None, str, int]] = []
    edit_positions: dict[str | None, int] = {}
    denied_ids: set[str] = set()
    position = 0
    decoder = json.JSONDecoder()
    for line in lines:
        # Claude Code writes compact records, so `raw_decode` almost always
        # consumes the whole line; anything else takes `decode`, which is what
        # `json.loads` does, so the same lines parse and the same are skipped.
        try:
            record, end = decoder.raw_decode(line)
        except ValueError:
            record, end = None, -1
        try:
            if end != len(line):
                record = decoder.decode(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("isSidechain"):
            continue
        message = record.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            name = block.get("name")
            if block_type == "tool_use" and name == "Bash":
                tool_input = block.get("input")
                command = tool_input.get("command") if isinstance(tool_input, dict) else None
                if isinstance(command, str) and command:
                    position += 1
                    tool_use_id = block.get("id")
                    requested.append((tool_use_id if isinstance(tool_use_id, str) else None, command, position))
            elif block_type == "tool_use" and name in _HOOK_EDIT_TOOL_PATH_FIELDS:
                position += 1
                tool_use_id = block.get("id")
                edit_positions[tool_use_id if isinstance(tool_use_id, str) else None] = position
            elif block_type == "tool_result" and block.get("is_error"):
                tool_use_id = block.get("tool_use_id")
                text = _tool_result_text(block.get("content"))
                if isinstance(tool_use_id, str) and all(marker in text for marker in _PRETOOLUSE_DENIAL_MARKERS):
                    denied_ids.add(tool_use_id)

    last_edit_position = max(
        (pos for tool_use_id, pos in edit_positions.items() if tool_use_id is None or tool_use_id not in denied_ids),
        default=0,
    )
    return [
        command
        for tool_use_id, command, command_position in requested
        if (tool_use_id is None or tool_use_id not in denied_ids) and command_position > last_edit_position
    ]


# Codex's own equivalent of _PRETOOLUSE_DENIAL_MARKERS: no confirmed wrapper
# string for a PreToolUse-denied call has been observed in a real Codex
# transcript, so _hook_collect_codex_transcript_commands makes no attempt to
# exclude one. That is the same safer direction Claude Code's own denial
# handling argues for: keeping a denied command in evidence costs an
# occasional false "ran", never a missed "ran".
_CODEX_COMMAND_TOOL_NAMES = frozenset({"Bash", "shell", "local_shell", "exec_command"})


def _hook_collect_codex_transcript_commands(transcript_path: Path) -> list[str] | None:
    """Evidence for a `command`/`command_if_changed` gate on a Codex Stop event.

    Codex's own rollout file (its `transcript_path`) is a JSONL log of
    `response_item` records, a different shape from Claude Code's own
    Message-API transcript that `_hook_collect_transcript_commands` reads. A
    classic shell call appears as a `function_call` item whose `arguments` is
    a JSON-encoded string carrying a `command` field (a string, or an argv
    list joined with spaces here); a turn run through Code Mode instead wraps
    any number of shell/apply_patch calls in one `custom_tool_call`
    (`name: "exec"`) whose `input` is the raw JavaScript that issued them.
    That JS text is kept whole as "the command", the same choice
    `_HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS` makes for a live PreToolUse call
    and for the same reason: a forbidden phrase still matches wherever it
    appears in it, with no per-argument parsing to get wrong.

    Returns None only when the transcript itself cannot be read, the same
    sentinel `_hook_collect_transcript_commands` uses.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    commands: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("type") != "response_item":
            continue
        item = record.get("payload")
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "custom_tool_call" and item.get("name") == "exec":
            text = item.get("input")
            if isinstance(text, str) and text:
                commands.append(text)
        elif item_type == "function_call" and item.get("name") in _CODEX_COMMAND_TOOL_NAMES:
            raw_arguments = item.get("arguments")
            # isinstance first, not a bare json.loads(... or "{}"): "arguments" is
            # documented as a JSON-encoded string, but a malformed record or a
            # future Codex shape carrying it pre-parsed (a dict/list) would
            # otherwise reach json.loads and raise TypeError, which nothing here
            # catches, crashing this whole Stop-event invocation instead of
            # skipping the one record, the same fail-open contract every other
            # per-record parse in this function already keeps.
            if not isinstance(raw_arguments, str):
                continue
            try:
                arguments = json.loads(raw_arguments)
            except ValueError:
                continue
            if not isinstance(arguments, dict):
                continue
            command = arguments.get("command")
            if isinstance(command, list):
                command = " ".join(str(part) for part in command)
            if isinstance(command, str) and command:
                commands.append(command)
    return commands


# A judge gate's prompt is rubric + diff + transcript excerpt, each bounded
# independently so one huge file or one long session can't build an unbounded
# `claude -p` argv. JSONL transcripts tokenize more densely than English prose
# (~1.7 chars/token rather than ~4), so these bounds keep the worst case
# comfortably under a 200K token limit while leaving margin for per-invocation
# system prompt and tool-definition overhead.
_HOOK_JUDGE_MAX_DIFF_CHARS = 60_000
_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS = 40_000

# An untracked file's own share of the diff budget above. One generated
# artifact or vendored blob a session happened to drop in the tree would
# otherwise consume the whole budget and truncate away every other new file,
# which is the opposite of what including untracked content is for: a judge
# gate needs to see each new file a change adds, not all of one of them.
_HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS = 10_000
# A judge call's own bound, deliberately separate from the 10s git status/diff
# calls above: those are local filesystem operations with nothing to wait on
# but disk, while this one is a full model invocation. 120s measured too tight
# in practice: a trivial `claude -p` call with no otari involvement at all
# measured over 2 minutes of wall-clock invocation overhead in one real run,
# unrelated to prompt size. Chosen with real headroom over that.
_HOOK_JUDGE_TIMEOUT_SECONDS = 300

# Each judge gate costs one model call, so one run evaluates only the
# highest-priority applicable gates and skips the rest.
_HOOK_JUDGE_DEFAULT_MAX_GATES = 5
_HOOK_JUDGE_MAX_GATES_CEILING = 20

# Shared by _hook_collect_judge_verdicts and _hook_collect_check_verdicts: how
# many of one run's applicable gates that function invokes at once. Independent
# of either gate type's own per-run count cap above/below: those bound how many
# gates a policy may apply at all (verifier's own is 20), this bounds how
# many of that count run at the same time, so one Stop event does not fork 20
# subprocesses simultaneously.
_HOOK_GATE_MAX_WORKERS = 8

# A per-call cap does not bound the total: every gate gets up to 300s, plus
# its own possible retry (_HOOK_JUDGE_PROMPT_TOO_LONG_MARKER), so 20 gates at
# the ceiling are up to 12,000s of judge calls alone. Claude Code's own command-hook timeout
# defaults to 600s, after which it kills the hook and discards its output
# entirely (see the hooks reference). That means the policy check itself never
# gets run at all, and every gate in the policy, mechanical and required
# ones included, goes unevaluated for that Stop event, not just the slow
# judge gates. This is a *total* elapsed-time budget shared across every
# judge gate and retry in one run (_hook_collect_judge_verdicts computes one
# deadline before its gate loop, not one budget per gate), leaving real
# margin under the 600s default for the git evidence collection and the
# `run_policy_check` call that still has to happen afterward. A gate whose turn comes up after the
# deadline has passed reports "error" without attempting the call at all,
# the same fail-open contract a missing `claude` binary already has.
_HOOK_JUDGE_TOTAL_BUDGET_SECONDS = 480

# Haiku, not the session's own (often larger) default model: a judge call is a
# small, structured pass/fail classification over bounded text, not the kind
# of task that needs a frontier model, and every judge gate in a policy costs
# one full invocation against the caller's own subscription (see
# _hook_run_judge). Overridable per-invocation with --judge-model /
# OTARI_HOOK_JUDGE_MODEL for a rubric that genuinely needs more capability.
#
# claude only: Codex's own model catalog has no equally stable "small model"
# name to hardcode the same way (confirmed against a real account: its own
# session history names a current default of "gpt-6-astra", not any of the
# "cheap tier" ids OpenAI's own docs name elsewhere, which is exactly the
# kind of drift a hardcoded guess here would silently go stale against).
# `_hook_run_judge` leaves `--model` off the codex backend's own invocation
# entirely when neither this nor --judge-model apply, falling back to
# whatever model that account already has configured as its own default,
# rather than risk naming one Codex might reject outright.
_HOOK_JUDGE_DEFAULT_MODEL = "claude-haiku-4-5-20251001"

# pi's own default when no --judge-model / OTARI_HOOK_JUDGE_MODEL applies:
# pi's own startup model is whatever its settings or catalog order happen to
# produce (often the first model listed, not a judge-sized one), so this
# names one on purpose. gpt-oss-120b is cheap, fast and reliable at the
# single JSON verdict a judge prompt demands, and is in the otari.ai catalog
# for every organization; pinned to Nebius as its provider. It is an Otari
# model id, so it resolves through the pi-otari extension's `otari` provider
# (`--provider otari`); a pi without pi-otari reports the model as missing
# and the judge gate degrades to "error" like any other unavailable backend.
_HOOK_PI_JUDGE_DEFAULT_PROVIDER = "otari"
_HOOK_PI_JUDGE_DEFAULT_MODEL = "nebius:openai/gpt-oss-120b"

_HOOK_JUDGE_PROMPT_TEMPLATE = """\
You are reviewing a code change against exactly one rule. Reply with exactly \
one JSON object and nothing else, no other prose, no markdown fence: \
{{"outcome": "pass" or "fail", "reasoning": "one or two sentences"}}.

Rule to judge:
{rubric}

Diff of the changes made this session:
{diff}

Transcript of the session that made this change:
{transcript}
"""


def _hook_extract_judge_transcript(transcript_path: Path) -> str:
    """The assistant's own text replies from the session transcript, for a judge gate's prompt.

    A raw transcript is mostly `tool_use`/`tool_result` payloads (a Bash
    call's own stdout, a Read's file contents, ...): bytes that dominate the
    file's size but carry no "why was this change made" signal a judge rubric
    can use, and the reason `_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS` needed a real
    ratio measurement rather than the char-per-token heuristic (see that
    constant's own comment). Keeping only each assistant record's own `text`
    content blocks is both smaller and more relevant than a raw byte slice of
    the file. `isSidechain` records (a subagent's own turn) are excluded, the
    same as `_hook_collect_transcript_commands`: not reasoning this session's
    own agent produced about the change under judgment. `thinking` blocks are
    excluded too: usually the more verbose, less-final restatement of the
    same `text` reply that follows it.

    Returns "" when the transcript cannot be read at all (missing,
    permissions) or carries no assistant text, the same as an empty
    transcript otherwise would: a judge gate degrades to diff-only evidence
    rather than treating this as a collection failure.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""

    texts: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("isSidechain") or record.get("type") != "assistant":
            continue
        message = record.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        texts.extend(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
    return "\n".join(texts)


def _hook_extract_codex_judge_transcript(transcript_path: Path) -> str:
    """The assistant's own text replies from a Codex rollout, for a judge gate's prompt.

    Codex's equivalent of `_hook_extract_judge_transcript`: an assistant
    reply is a `response_item` of type `message`, `role: "assistant"`, its
    own text under `content[].type == "output_text"` (`input_text` is the
    role Codex gives the other direction (developer/user turns), which
    carry no judgment about this session's own work).

    Returns "" when the transcript cannot be read at all, or carries no
    assistant text, the same as `_hook_extract_judge_transcript`.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""

    texts: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("type") != "response_item":
            continue
        item = record.get("payload")
        if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        texts.extend(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "output_text" and isinstance(block.get("text"), str)
        )
    return "\n".join(texts)


_GIT_LOCATION_VARS = frozenset({"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"})


def _hook_list_files(repo_root: Path, *flags: str) -> list[str] | None:
    """`git ls-files` for `repo_root` with `flags`, or None when Git could not list them.

    Inside a Git hook, Git exports `GIT_DIR`, `GIT_WORK_TREE` and `GIT_INDEX_FILE`, which override `cwd`.
    They are dropped so the list is always for `repo_root` and not for whichever repository ran the hook.
    """
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_VARS}
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, explicit cwd
            ["git", "ls-files", *flags, "--exclude-standard", "-z"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    return [path for path in result.stdout.split("\0") if path]


def _hook_untracked_paths(repo_root: Path) -> list[str] | None:
    """Paths Git does not track and the ignore rules do not exclude.

    `--exclude-standard` is what keeps a judge prompt free of `.venv`,
    `node_modules` and build output: without it this lists every ignored file
    in the tree, which is most of it.

    None is the same fail sentinel `_hook_collect_diff` returns, and it is not
    the empty list: a tree with nothing untracked in it and a tree whose
    untracked files could not be listed produce identical evidence, so
    collapsing them would send a judge an empty diff for a change made
    entirely of new files.
    """
    return _hook_list_files(repo_root, "--others")


def _hook_repo_files(repo_root: Path) -> list[str] | None:
    """Paths a guardrail glob can match: tracked files plus untracked ones the ignore rules keep.

    A file created this session counts, so a glob naming it is not reported as matching nothing.
    None means Git could not list them, and the caller skips the check rather than report on a guess.
    """
    return _hook_list_files(repo_root, "--cached", "--others")


def _hook_render_untracked_file(repo_root: Path, path: str) -> str:
    """One untracked file as the `new file` hunk `git diff` would emit for it.

    Rendered here rather than by shelling out to `git diff --no-index
    /dev/null <path>` per file: that is one subprocess per new file, and its
    `/dev/null` operand is a POSIX path that Git for Windows does not resolve,
    so a Windows clone would silently get nothing. The output shape is the
    same either way, which is what a judge gate reads.

    A symlink is rendered as its own link text and its target is never
    opened, which is also what Git stores for one. The ignore rules filter
    the link's path and say nothing about where it points, so following one
    would read a file outside the repository entirely (a credentials file in
    the home directory, say) into a prompt that leaves the machine. Regular
    files open with `O_NOFOLLOW` so that a path swapped for a symlink between
    the check and the open fails rather than resolving.

    A file that exists but cannot be read is named with its content left out,
    rather than dropped: silence here would shorten the change a judge rules
    on without saying so.
    """
    full = repo_root / path
    header = f"diff --git a/{path} b/{path}\nnew file\n"
    if full.is_symlink():
        try:
            return f"{header}Symlink to {os.readlink(full)}, target not read.\n"
        except OSError:
            return f"{header}Symlink, target not read.\n"
    try:
        # O_NOFOLLOW is POSIX-only; Windows creation of a symlink is itself a
        # privileged operation, and is_symlink above still covers the
        # unraced case there.
        descriptor = os.open(full, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as handle:
            # Bounded so a multi-gigabyte artifact dropped in the tree is never
            # read into memory whole. 4 bytes per character is UTF-8's own
            # maximum, so this cannot truncate below the character budget.
            raw = handle.read(_HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS * 4 + 1)
    except OSError:
        return f"{header}Unreadable, content not shown.\n"
    if b"\0" in raw:
        # Git's own heuristic for binary, and a judge gate has nothing to read
        # in the bytes anyway.
        return f"{header}Binary file, content not shown.\n"
    content = raw.decode("utf-8", errors="replace")
    if len(content) > _HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS:
        content = content[:_HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS] + "\n... (file truncated)"
    lines = content.splitlines()
    body = "".join(f"+{line}\n" for line in lines)
    return f"{header}--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n{body}"


def _hook_collect_untracked_diff(repo_root: Path, budget: int) -> str | None:
    """Every untracked file as a new-file diff, up to `budget` characters.

    Whole files only: a partial file is cut at the per-file bound above, and
    once the next one does not fit the budget this stops rather than emitting
    a fragment a judge gate would read as the end of the change. None
    propagates `_hook_untracked_paths`'s own fail sentinel.
    """
    if budget <= 0:
        return ""
    paths = _hook_untracked_paths(repo_root)
    if paths is None:
        return None
    rendered: list[str] = []
    used = 0
    for path in paths:
        hunk = _hook_render_untracked_file(repo_root, path)
        if used + len(hunk) > budget:
            break
        rendered.append(hunk)
        used += len(hunk)
    return "".join(rendered)


class _DiffRange(NamedTuple):
    """A change runs from the commit `base` to the commit `head`, or to the working tree when `head` is None."""

    base: str = "HEAD"
    head: str | None = None

    def git_diff_args(self) -> list[str]:
        """Return the revision arguments `git diff` takes for this range."""
        return [self.base] if self.head is None else [self.base, self.head]


def _hook_collect_diff(repo_root: Path, diff_range: _DiffRange = _DiffRange()) -> str | None:
    """Return the diff over `diff_range` for a judge gate's prompt, or None when Git cannot produce it.

    The diff is capped in length.

    A range ending at the working tree adds every untracked file as a new-file hunk,
    because a change that adds a capability is mostly files Git has never seen.
    A range ending at a commit is read from Git objects alone, so nothing in the working tree reaches it.

    NOTE: None is distinct from an empty diff, and a failure never raises.
    An exception here would stop every other gate in the policy from being evaluated.
    Output is decoded with `errors="replace"`, because a tracked file's bytes need not be valid UTF-8.
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, explicit cwd
            ["git", "diff", *diff_range.git_diff_args()],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    diff = result.stdout
    if diff_range.head is None:
        # Tracked first, and it keeps whatever of the budget it needs: an edit to
        # an existing file is the more precise evidence, since its hunk carries the
        # surrounding code a new file has none of.
        untracked = _hook_collect_untracked_diff(repo_root, _HOOK_JUDGE_MAX_DIFF_CHARS - len(diff))
        if untracked is None:
            return None
        diff += untracked
    if len(diff) > _HOOK_JUDGE_MAX_DIFF_CHARS:
        click.echo(
            f"otari: diff is {len(diff):,} characters, over the {_HOOK_JUDGE_MAX_DIFF_CHARS:,} limit; "
            "judge gates will see only the first that many.",
            err=True,
        )
        diff = diff[:_HOOK_JUDGE_MAX_DIFF_CHARS] + "\n... (diff truncated)"
    return diff


def _hook_build_judge_prompt(rubric: str, diff: str, transcript: str) -> str:
    return _HOOK_JUDGE_PROMPT_TEMPLATE.format(
        rubric=rubric,
        diff=diff or "(no diff collected)",
        transcript=transcript or "(no transcript collected)",
    )


# ~4 characters per token is the usual rule of thumb for English prose (the
# same order of magnitude Anthropic's own docs use for rate-limit planning).
# Not a real tokenizer count: getting an exact one would mean either bundling
# a tokenizer or a network call to a counting endpoint, and this estimate is
# only ever surfaced in the dry-run audit trail, never used for anything that
# needs to be exact.
_HOOK_JUDGE_CHARS_PER_TOKEN_ESTIMATE = 4


def _hook_estimate_tokens(text: str) -> int:
    return len(text) // _HOOK_JUDGE_CHARS_PER_TOKEN_ESTIMATE


def _hook_judge_log_path() -> Path:
    """Where every real judge-gate model call is locally, append-only logged.

    Under the user's home directory, not the repo: a `claude -p` invocation
    is billed against the machine's own subscription regardless of which
    repo triggered it, so the audit trail belongs somewhere that survives a
    `git clean` and is never accidentally committed.
    """
    return Path.home() / ".otari" / "judge-calls.log"


def _hook_judge_workdir() -> Path:
    """Where the judge gate's own `claude -p` call runs, instead of the caller's repo.

    That call's prompt is fully self-contained text (rubric, diff, transcript
    excerpt), so it never needs to run from the repo it is judging. Running it
    there would trigger the repo's own `Stop` hook in a recursive loop, since
    Claude Code resolves `.claude/settings.local.json` by directory.

    A plain isolated directory, not a "disable hooks" flag (`--safe-mode` or
    `--bare`; the latter also breaks OAuth/keychain auth) for one deliberate
    reason: `--safe-mode`/`--bare` foreclose ever attaching a hook to this
    specific call on purpose, which is very nearly the point of a `judge`
    gate calling out to a model at all. A dedicated directory under
    `~/.otari/` (not the shared system temp root, and not the repo being
    judged) is a stable, otari-owned place a future judge-specific hook or
    its own guardrail could live, the same reasoning
    `_hook_judge_log_path` already applies to the audit log. Today it holds
    nothing, so nothing resolves from it: no hooks, since Claude Code walks
    up from `cwd` looking for a `.claude/settings.local.json` and finds none
    there, narrower than `--safe-mode`'s guarantee (project-scoped only, not
    a hypothetical user- or enterprise-level hook), which does not matter
    here because `otari hook setup` only ever writes to a repo's own
    project-scoped settings, never to the user's.
    """
    workdir = Path.home() / ".otari" / "judge-workdir"
    workdir.mkdir(parents=True, exist_ok=True)
    return workdir


# Guards _hook_log_judge_call's own read-modify-write (open, write, close)
# against interleaving: _hook_collect_judge_verdicts invokes multiple gates'
# judge calls concurrently (_HOOK_GATE_MAX_WORKERS), each logging through
# this same function from its own worker thread. A single write() of one
# short line happens to be atomic on a POSIX append-mode fd for anything
# under the platform's own pipe-buffer size, but that is an OS-level
# coincidence this module should not depend on, and does not hold the same
# way on every platform this codebase supports (Windows included).
_HOOK_JUDGE_LOG_LOCK = threading.Lock()


def _hook_log_judge_call(repo_root: Path, gate_id: str, outcome: str, *, detail: str | None = None) -> None:
    """Append one line for a judge-gate model call this process actually attempted (or, in
    `--judge-dry-run`, would have attempted).

    Best-effort: a failure to write this log (a read-only home directory, a
    full disk) must never turn into a failed hook, so any OSError here is
    swallowed rather than propagated. Records only enough to answer "how
    many real model calls has this run, for which gate, and when", plus, for
    a dry-run line, the estimated prompt size: never the rubric, diff,
    transcript, or the model's own output, none of which belongs in a
    plaintext file kept indefinitely.
    """
    try:
        log_path = _hook_judge_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = f"{datetime.now(UTC).isoformat()} repo={repo_root} gate={gate_id!r} outcome={outcome}"
        if detail:
            line += f" detail={detail!r}"
        with _HOOK_JUDGE_LOG_LOCK, log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(line + "\n")
    except OSError:
        pass


# The prompt tells the model to reply with exactly one JSON object, no
# markdown fence, but a model wrapping it in one anyway (```json ... ```)
# is common enough in practice (confirmed against a real `claude -p` call)
# that treating it as a parse failure would report "error" on an answer
# that was, in substance, a real and well-formed verdict.
_HOOK_JUDGE_CODE_FENCE = re.compile(r"^```(?:json)?\s*\n(.*)\n```\s*$", re.DOTALL)


def _hook_strip_judge_code_fence(raw: str) -> str:
    stripped = raw.strip()
    fence_match = _HOOK_JUDGE_CODE_FENCE.match(stripped)
    return fence_match.group(1).strip() if fence_match else stripped


# The exact wording of `claude -p`'s own "prompt is too long" rejection,
# confirmed against a real call, on stdout rather than stderr and with a
# zero-token usage report (the request was rejected before any tokenization
# was billed). Matched case-insensitively as a substring, not parsed further:
# this is a signal to retry smaller, not a value this command needs to carry.
_HOOK_JUDGE_PROMPT_TOO_LONG_MARKER = "prompt is too long"

# The prompt asks for "one or two sentences" but nothing enforces that on
# the model's side, so what a judge gate carries into its verdict is bounded
# here rather than by whatever the model chose to write.
_HOOK_MAX_JUDGE_REASONING_LENGTH = 4_096


# Set in the environment of every model-CLI call `otari hook` and `otari guardrails generate` make, so a
# hook the extension registers inside that call (pi-otari does, user-wide) exits at once rather than
# judging the judge, wherever the call's own working directory sits.
_HOOK_NESTED_ENV = "OTARI_HOOK_IN_JUDGE"


def _hook_nested_env() -> dict[str, str]:
    return {**os.environ, _HOOK_NESTED_ENV: "1"}


def _hook_run_judge_subprocess(
    argv: list[str],
    prompt: str,
    *,
    deadline: float,
    label: str,
    unwrap: Callable[[str], str] | None = None,
) -> tuple[str, str]:
    """Shared tail of every judge-CLI backend's own invocation: run `argv`, parse its
    stdout as the one JSON verdict object the judge prompt demands; return (outcome, reasoning).

    `_hook_call_claude_p`, `_hook_call_codex_exec` and `_hook_call_pi_p` build their own
    `argv` (each backend's own flags are backend-specific: see each
    function's own docstring for why) and hand it here for everything after
    that: launching it, bounding it to what is left of the shared
    `deadline`, and turning its stdout into a verdict. `label` (`"claude
    -p"`/`"codex exec"`/`"pi -p"`) names the backend in every message this produces,
    the only difference in what each backend's own error/success text reads.

    outcome is always one of "pass"/"fail"/"error": a nonzero exit, a
    timeout, or output that is not the single JSON object the prompt demands
    are all "error", carrying the failure detail as reasoning rather than
    raising.

    Runs with `cwd` set to `_hook_judge_workdir()`, never the repo being
    judged: see that function's own docstring for why (a real recursive
    incident) and why that is an isolated directory rather than a
    hooks-disabling flag.

    `deadline` (a `time.monotonic()` timestamp, see
    `_HOOK_JUDGE_TOTAL_BUDGET_SECONDS`) is shared across every gate and retry
    in one run, not a fresh budget per call: already past it, this returns
    "error" without ever touching `subprocess`; still short of it, the
    subprocess timeout is capped to whatever is left, never more than
    `_HOOK_JUDGE_TIMEOUT_SECONDS`.

    `unwrap` takes the answer out of a backend's output envelope before it is read.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "error", "judge time budget exhausted before this call could start"

    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, resolved executable path
            argv,
            input=prompt,
            cwd=_hook_judge_workdir(),
            env=_hook_nested_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=min(_HOOK_JUDGE_TIMEOUT_SECONDS, remaining),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "error", f"{label} did not respond within {min(_HOOK_JUDGE_TIMEOUT_SECONDS, remaining):.0f}s"
    except (OSError, ValueError) as exc:
        # OSError: `_hook_judge_workdir()`'s own `mkdir` (permissions, disk
        # full) or the subprocess launch itself (the binary disappearing
        # between `shutil.which` and this call). ValueError: an embedded NUL
        # byte, which a diff or transcript can carry (confirmed: `subprocess`
        # raises "embedded null byte" for one in an argv element, the reason
        # the prompt goes over stdin above rather than as a trailing
        # argument). Both used to propagate uncaught, exiting `otari hook`
        # before any gate was evaluated, mechanical and required ones
        # included.
        return "error", f"could not run {label} ({exc})"

    stdout = unwrap(result.stdout) if unwrap else result.stdout
    if result.returncode != 0:
        detail = result.stderr.strip() or stdout.strip() or result.stdout.strip()
        return "error", f"{label} exited {result.returncode}: {detail[:500]}"

    try:
        verdict = json.loads(_hook_strip_judge_code_fence(stdout))
    except ValueError:
        return "error", f"{label} did not return valid JSON: {stdout[:500]!r}"

    outcome = verdict.get("outcome") if isinstance(verdict, dict) else None
    reasoning = verdict.get("reasoning") if isinstance(verdict, dict) else None
    if outcome not in ("pass", "fail") or not isinstance(reasoning, str):
        return "error", f"{label} returned an unrecognized verdict shape: {stdout[:500]!r}"

    return outcome, reasoning[:_HOOK_MAX_JUDGE_REASONING_LENGTH]


def _claude_p_usage(envelope: Mapping[str, Any]) -> list[ModelUsage]:
    """What each model a `claude -p` call ran on used, from its JSON envelope's `modelUsage`."""
    by_model = envelope.get("modelUsage")
    if not isinstance(by_model, dict):
        return []

    def tokens(counts: Mapping[str, Any], key: str) -> int:
        value = counts.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0

    return [
        ModelUsage(
            provider="anthropic",
            model=model,
            input_tokens=tokens(counts, "inputTokens"),
            output_tokens=tokens(counts, "outputTokens"),
            cache_read_tokens=tokens(counts, "cacheReadInputTokens"),
            cache_write_tokens=tokens(counts, "cacheCreationInputTokens"),
        )
        for model, counts in by_model.items()
        if isinstance(model, str) and isinstance(counts, dict)
    ]


def _claude_p_answer(stdout: str, usage: list[ModelUsage] | None) -> str:
    """The answer inside `claude -p --output-format json`'s envelope, noting in `usage` what it used.

    Output that is not that envelope is the answer as it stands.
    """
    try:
        envelope = json.loads(stdout)
    except ValueError:
        return stdout
    if not isinstance(envelope, dict) or envelope.get("type") != "result":
        return stdout
    if usage is not None:
        usage.extend(_claude_p_usage(envelope))
    answer = envelope.get("result")
    return answer if isinstance(answer, str) else ""


def _hook_call_claude_p(
    claude_path: str, model: str, prompt: str, *, deadline: float, usage: list[ModelUsage] | None = None
) -> tuple[str, str]:
    """One `claude -p --model <model>` invocation; return (outcome, reasoning).

    `claude -p`'s own "prompt is too long" rejection exits nonzero with the
    message on stdout, not stderr (confirmed against a real call), which is
    why `_hook_run_judge_subprocess` falls back to stdout for its own error
    detail when stderr is empty.

    `--tools ""` and `--strict-mcp-config`: this call's own prompt embeds the
    diff and transcript verbatim, both attacker-influenceable (a crafted diff
    or transcript could talk the model into more than a verdict; see the
    `judge` gate type's own docstring on this), and it never needs a tool to
    do its one job (read a prompt, emit one JSON object). `--tools ""`
    disables every built-in tool; `--strict-mcp-config` with no `--mcp-config`
    means no MCP server loads either, including one configured for the
    repo being judged. Confirmed this still produces a normal verdict (and,
    since it skips loading tool/MCP definitions into the system prompt,
    measured cheaper than the same call without these flags).

    `--output-format json` wraps the answer with the tokens the call used, noted in `usage`.
    """
    argv = [claude_path, "--model", model, "--tools", "", "--strict-mcp-config", "--output-format", "json", "-p"]
    return _hook_run_judge_subprocess(
        argv, prompt, deadline=deadline, label="claude -p", unwrap=lambda stdout: _claude_p_answer(stdout, usage)
    )


def _hook_call_codex_exec(codex_path: str, model: str | None, prompt: str, *, deadline: float) -> tuple[str, str]:
    """One `codex exec -` invocation; return (outcome, reasoning).

    `model` is `None` when `--judge-model`/`OTARI_HOOK_JUDGE_MODEL` named
    none specifically (see
    `_HOOK_JUDGE_DEFAULT_MODEL`'s own comment on why this backend gets no
    hardcoded "small model" default the way `claude` does): `--model` is then
    left off the invocation entirely, letting Codex fall back to whatever
    model this account already has configured as its own default, rather
    than risk naming one this build/account might reject outright.

    Codex's own non-interactive one-shot mode: the prompt goes over stdin
    (`-` in place of a positional prompt argument, `codex exec`'s own way of
    reading one), matching `_hook_call_claude_p`'s own choice for the same
    reason (a diff or transcript can carry an embedded NUL byte, which
    `subprocess` rejects in an argv element but not in piped input).

    `--sandbox read-only` and `--ask-for-approval never` keep this call from
    taking any action even if the model attempts one: this call's own prompt
    embeds the diff and transcript verbatim, both attacker-influenceable (see
    JudgeGate's own docstring on this), and Codex documents no flag to drop
    tool/MCP definitions from the prompt entirely the way `_hook_call_claude_p`'s
    `--tools ""`/`--strict-mcp-config` do, so this only bounds what an
    attempted tool call could *do*, not whether the model attempts one; the
    isolated `_hook_judge_workdir()` this runs in already limits what a
    read-only sandboxed attempt could see either way. `--skip-git-repo-check`
    because that workdir is a plain directory, not a repository, and
    `--ephemeral` so this one-shot call leaves no rollout file behind for a
    future Stop event's own transcript scan to mistake for real session
    evidence.

    outcome is always one of "pass"/"fail"/"error", the same contract
    `_hook_call_claude_p` returns: `codex exec` prints only the final agent
    message to stdout, progress to stderr, matched here by parsing that
    stdout as the single JSON object the prompt demands.

    No equivalent to `_hook_call_claude_p`'s "prompt is too long" retry:
    Codex's own rejection wording for an oversize prompt has not been
    confirmed against a real call, so `_hook_run_judge` never applies that
    retry to this backend rather than match a marker string that might never
    fire.
    """
    argv = [codex_path, "exec", "-"]
    if model is not None:
        argv += ["--model", model]
    argv += [
        "--sandbox",
        "read-only",
        "--ask-for-approval",
        "never",
        "--skip-git-repo-check",
        "--ephemeral",
        "--color",
        "never",
    ]
    return _hook_run_judge_subprocess(argv, prompt, deadline=deadline, label="codex exec")


def _pi_print_argv(pi_path: str, model: str | None, *, judge: bool) -> list[str]:
    """argv for one non-interactive pi call: shared by the judge and `guardrails generate` backends.

    `--mode json` rather than plain text: a reasoning model's thinking can
    land in pi's plain-text print output ahead of the answer (seen with
    gpt-oss-120b), which a verdict parser cannot tell from the answer itself.
    JSON mode emits one event per line with thinking and text as separate
    content blocks; `_pi_final_text` keeps only the answer.

    An explicit model is passed through as given, as a pi `--model` pattern
    (`otari/<id>`, or any other provider pi knows). With none, a judge call
    (`judge`) gets `_HOOK_PI_JUDGE_DEFAULT_MODEL` on the Otari provider, and a
    `guardrails generate` call gets pi's own configured default, as the claude
    and codex backends do there.
    """
    argv = [
        pi_path,
        "-p",
        "--mode",
        "json",
        "--no-tools",
        "--no-session",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--offline",
    ]
    if model is not None:
        argv += ["--model", model]
    elif judge:
        argv += ["--provider", _HOOK_PI_JUDGE_DEFAULT_PROVIDER, "--model", _HOOK_PI_JUDGE_DEFAULT_MODEL]
    return argv


def _pi_final_text(stdout: str) -> str:
    """The last assistant message's text from pi's `--mode json` event stream.

    pi exits 0 even when the model call itself failed (an API 400, an
    unknown model): that shows up only as the assistant message's own
    `stopReason: "error"` and `errorMessage`, returned here as the text so
    the caller's own "not valid JSON" error carries the real reason. Output
    with no assistant message at all is returned unchanged for the same
    reason.
    """
    final: dict[str, Any] | None = None
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") != "message_end":
            continue
        message = event.get("message")
        if isinstance(message, dict) and message.get("role") == "assistant":
            final = message
    if final is None:
        return stdout
    if final.get("stopReason") == "error":
        return f"pi error: {final.get('errorMessage') or 'unknown error'}"
    content = final.get("content")
    if not isinstance(content, list):
        return ""
    return "".join(
        block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
    )


def _hook_call_pi_p(pi_path: str, model: str | None, prompt: str, *, deadline: float) -> tuple[str, str]:
    """One `pi -p` invocation; return (outcome, reasoning).

    `model` is `None` when `--judge-model`/`OTARI_HOOK_JUDGE_MODEL` named
    none specifically: `_HOOK_PI_JUDGE_DEFAULT_MODEL` is then used (see its
    comment, and `_pi_print_argv` for the full argv and why it is JSON mode).

    The prompt goes over stdin with no positional message: pi's print mode
    prepends piped stdin to the first prompt (docs/cli.md, "Piped stdin"),
    so stdin alone is the whole prompt, and, as for the other backends, a
    diff or transcript with an embedded NUL byte survives stdin but not an
    argv element.

    `--no-tools` leaves the model nothing to call, since this prompt embeds
    the diff and transcript verbatim and both are attacker-influenceable (see
    JudgeGate's own docstring). `--no-session` leaves no session file behind,
    and `--no-skills`, `--no-prompt-templates` and `--no-context-files` keep
    the call from loading the user's own skills, templates, AGENTS.md or
    CLAUDE.md, which would only add noise to a one-shot classification.
    `--offline` skips pi's startup network work (model catalog refresh).

    Unlike `_hook_call_claude_p`, this does not turn extensions off, on
    purpose: the pi-otari extension is installed user-wide and has to load
    here so a model routed through Otari resolves. That extension also
    registers `otari hook --harness pi` on pi's Stop event, so this call
    would re-enter the hook were nothing else in the way. What stops the loop
    is `_HOOK_NESTED_ENV`, which this call's environment carries and which
    makes the nested `otari hook` exit 0 at once, even where `$HOME` is itself
    a repository whose guardrail has a judge gate.

    outcome is always one of "pass"/"fail"/"error", the same contract
    `_hook_call_claude_p` returns, parsed from pi's stdout. No "prompt is too
    long" retry: pi's own wording for it is unconfirmed, so
    `_hook_run_judge` never applies that retry to this backend.
    """
    return _hook_run_judge_subprocess(
        _pi_print_argv(pi_path, model, judge=True), prompt, deadline=deadline, label="pi -p", unwrap=_pi_final_text
    )


# Binary name `shutil.which` resolves for each judge_cli backend.
# _hook_run_judge's own inline dispatch (not a dict of the two caller
# functions: their `model` parameter is optional for codex, required for
# claude, and a dict's value type would otherwise have to widen to the union
# of both, losing the distinction a type checker could otherwise hold onto)
# picks which one to call.
_JUDGE_CLI_BINARY_NAMES = {"claude": "claude", "codex": "codex", "pi": "pi"}

# Which judge_cli backend a gate gets when neither it nor --judge-cli names
# one: whichever CLI the harness actually invoking this hook run is itself
# built on. See _hook_collect_judge_verdicts for the full precedence order.
# pi prefers its own CLI (so the user's configured pi model and any
# Otari routing apply), then whichever of the other two is installed.
_JUDGE_CLI_DEFAULT_BY_HARNESS = {"claude-code": ("claude",), "codex": ("codex",), "pi": ("pi", "claude", "codex")}


def _hook_resolve_judge_cli(candidates: tuple[str, ...]) -> tuple[str, str] | None:
    """First of `candidates` (in that order) whose own binary is found on PATH; None if none are."""
    for name in candidates:
        binary = shutil.which(_JUDGE_CLI_BINARY_NAMES[name])
        if binary:
            return name, binary
    return None


def _parse_judge_cli(ctx: click.Context, param: click.Parameter, value: str | None) -> tuple[str, ...] | None:
    """Parse `--judge-cli`/`OTARI_HOOK_JUDGE_CLI`: a comma-separated, ordered judge_cli override.

    None (unset) means "no session-wide override": a gate's own `judge_cli`
    still wins over it either way, and a gate naming none of its own falls
    back to the invoking harness's own default (`_JUDGE_CLI_DEFAULT_BY_HARNESS`).
    """
    if value is None:
        return None
    names = tuple(name.strip() for name in value.split(",") if name.strip())
    unsupported = [name for name in names if name not in _JUDGE_CLI_BINARY_NAMES]
    if not names or unsupported:
        raise click.BadParameter(
            f"must be a comma-separated list of: {', '.join(sorted(_JUDGE_CLI_BINARY_NAMES))} (got {value!r})."
        )
    return names


def _hook_run_judge(
    rubric: str,
    diff: str,
    transcript: str,
    *,
    judge_cli: tuple[str, ...],
    model: str | None,
    deadline: float,
    dry_run: bool = False,
    usage: list[ModelUsage] | None = None,
) -> tuple[str, str]:
    """Invoke the first available `judge_cli` backend for one judge gate's rubric; return (outcome, reasoning).

    Otari itself never calls a model (see JudgeGate's own docstring); this is
    that call, made locally against whatever subscription the resolved CLI
    itself is signed into, not billed through Otari.

    `model` is the caller's own explicit choice (`--judge-model`/
    `OTARI_HOOK_JUDGE_MODEL`), or `None` for "no explicit choice, use this
    backend's own default": `claude` gets `_HOOK_JUDGE_DEFAULT_MODEL`
    (Haiku); `pi` gets `_HOOK_PI_JUDGE_DEFAULT_MODEL` on the Otari provider;
    `codex` gets none at all, `_hook_call_codex_exec` then omitting `--model`
    entirely (see `_HOOK_JUDGE_DEFAULT_MODEL`'s own comment on why). Resolved after `judge_cli`, not before:
    which default applies depends on which backend actually gets picked.

    `judge_cli` is the already-resolved preference order for this one gate
    (a gate's own `judge_cli`, else `--judge-cli`/`OTARI_HOOK_JUDGE_CLI`, else
    the invoking harness's own default; see `_hook_collect_judge_verdicts`).
    `_hook_resolve_judge_cli` picks the first entry whose own binary is on
    PATH; this is what lets a gate listing `judge_cli: [claude, codex]` still
    get a verdict on a machine with only one of the two installed, and what
    makes a bare, single-entry list behave exactly as a hardcoded "claude"
    always did before this existed.

    `dry_run` skips the real call entirely, before ever touching `shutil.which`
    or `subprocess`: the wire contract has no fourth outcome to spell "this
    was never really run", so it reports the same `"error"` a real failed
    call would, with a `reasoning` that says so explicitly and estimates the
    prompt's size, never `"pass"`/`"fail"`, which would misrepresent a
    verdict nothing actually produced. `deadline` (see
    `_HOOK_JUDGE_TOTAL_BUDGET_SECONDS`) is passed through to both attempts
    below unchanged either way, since it is one shared budget across the
    whole run, not a fresh one per call.

    A "prompt is too long" rejection retries once with `transcript` dropped
    entirely: the transcript is supplementary "why" context for a judge
    rubric, the diff is the primary evidence, so a diff-only retry is a
    strictly better fallback than reporting no verdict at all. Only for that
    specific rejection, only once, and only against the `claude` backend
    (`_hook_call_codex_exec`'s own docstring says why Codex gets no
    equivalent yet): any other failure, or a rejection that persists with no
    transcript left to drop, reports "error" as it always has.

    `usage` collects what each call used, where the backend says (only `claude` does).
    """
    if dry_run:
        prompt = _hook_build_judge_prompt(rubric, diff, transcript)
        estimated_tokens = _hook_estimate_tokens(prompt)
        return (
            "error",
            f"--judge-dry-run: real {'/'.join(judge_cli)} call skipped; prompt would have been "
            f"{len(prompt):,} chars (~{estimated_tokens:,} tokens estimated at "
            f"~{_HOOK_JUDGE_CHARS_PER_TOKEN_ESTIMATE} chars/token).",
        )

    resolved = _hook_resolve_judge_cli(judge_cli)
    if resolved is None:
        tried = ", ".join(_JUDGE_CLI_BINARY_NAMES[name] for name in judge_cli)
        return "error", f"none of the configured judge CLI(s) were found on PATH: {tried}"
    backend, binary_path = resolved

    def call(prompt_text: str) -> tuple[str, str]:
        if backend == "claude":
            return _hook_call_claude_p(
                binary_path,
                model if model is not None else _HOOK_JUDGE_DEFAULT_MODEL,
                prompt_text,
                deadline=deadline,
                usage=usage,
            )
        if backend == "pi":
            return _hook_call_pi_p(binary_path, model, prompt_text, deadline=deadline)
        return _hook_call_codex_exec(binary_path, model, prompt_text, deadline=deadline)

    outcome, reasoning = call(_hook_build_judge_prompt(rubric, diff, transcript))
    if (
        backend == "claude"
        and outcome == "error"
        and transcript
        and _HOOK_JUDGE_PROMPT_TOO_LONG_MARKER in reasoning.lower()
    ):
        outcome, reasoning = call(_hook_build_judge_prompt(rubric, diff, ""))
    return outcome, reasoning


class _GateRun(NamedTuple):
    """When a judge or verifier gate ran, and what a judge's model calls used."""

    started_ns: int
    ended_ns: int
    usage: tuple[ModelUsage, ...] = ()


def _usage_by_model(usages: list[ModelUsage]) -> tuple[ModelUsage, ...]:
    """One gate's model calls, a retry's tokens added in, as one total per model, the most used first."""
    totals: dict[tuple[str, str], ModelUsage] = {}
    for usage in usages:
        key = (usage.provider, usage.model)
        seen = totals.get(key)
        totals[key] = (
            usage
            if seen is None
            else ModelUsage(
                provider=usage.provider,
                model=usage.model,
                input_tokens=seen.input_tokens + usage.input_tokens,
                output_tokens=seen.output_tokens + usage.output_tokens,
                cache_read_tokens=seen.cache_read_tokens + usage.cache_read_tokens,
                cache_write_tokens=seen.cache_write_tokens + usage.cache_write_tokens,
            )
        )
    return tuple(
        sorted(
            totals.values(),
            key=lambda usage: usage.input_tokens + usage.output_tokens + usage.cache_read_tokens,
            reverse=True,
        )
    )


class _JudgedChange(NamedTuple):
    """A judge gate reads a change's paths, its diff and, for a session, the transcript that made it."""

    repo_root: Path
    changed_paths: list[str]
    diff_range: _DiffRange = _DiffRange()
    transcript_path: str | None = None


class _JudgeSettings(NamedTuple):
    """One judge run uses a gate cap, a model, a dry-run flag, a transcript format and a CLI fallback order.

    `max_gates` is how many applicable gates the run evaluates.
    It has no default, so a caller cannot drop the configured cap by accident.
    """

    max_gates: int
    model: str | None = None
    dry_run: bool = False
    harness: str = "claude-code"
    cli_override: tuple[str, ...] | None = None


def _hook_collect_judge_verdicts(
    spec: PolicySpec, change: _JudgedChange, settings: _JudgeSettings, runs: dict[str, _GateRun] | None = None
) -> list[JudgeVerdict]:
    """Run the highest-priority applicable judge gates, up to `settings.max_gates`, one model-CLI call each,
    up to `_HOOK_GATE_MAX_WORKERS` of them concurrently.

    Reads `rubric`/`when_changed` off the already-parsed policy the caller
    evaluates below, so there is one parse of a guardrail per hook event and
    no way for the gates judged here to differ from the gates checked there.

    A judge gate with `when_changed` is skipped locally, before ever reading
    the diff/transcript or shelling out to `claude -p`, when none of
    `change.changed_paths` matches its globs (`domain.evaluators.matched_changed_paths`,
    the same grammar `evaluate_judge`'s own applicability check uses). This
    skips work only: submitting no verdict
    for a skipped gate resolves `not_applicable` there independently, the
    same as it would if this function ran the model call and got `pass`
    anyway. A gate with no `when_changed` at all keeps its unconditional,
    every-Stop-event behavior.

    `settings.dry_run` runs everything except the model call itself, audit lines included.
    The audit log therefore counts the calls a real run would make.

    `settings.harness` picks the transcript format `change.transcript_path` is read as,
    Claude Code's Message-API transcript or Codex's rollout JSONL.
    It also supplies the default judge CLI order (`_JUDGE_CLI_DEFAULT_BY_HARNESS`) for a gate that names none.
    Precedence, most specific first, is the gate's own `JudgeGate.judge_cli`, then `settings.cli_override`,
    then that harness default.
    A list naming more than one CLI is an ordered fallback, and the first one found on PATH is invoked.

    Gates run concurrently (a `ThreadPoolExecutor`, not `asyncio`: each
    worker's own time is spent blocked inside `subprocess.run`, ordinary
    blocking I/O a thread waits on fine, not a coroutine-friendly awaitable),
    capped at `_HOOK_GATE_MAX_WORKERS` at once. `_hook_log_judge_call` is
    safe to call from every worker thread (`_HOOK_JUDGE_LOG_LOCK`); nothing
    else a worker touches is shared mutable state (`diff`/`transcript`/
    `deadline` are read-only from every worker's own perspective, and
    `_hook_judge_workdir()` is a directory each `claude -p`/`codex exec`
    subprocess uses independently, not a file the workers write themselves).
    The returned list keeps the order the gates run in:
    `ThreadPoolExecutor.map` yields results in the order its inputs were
    given, not completion order.
    Each gate past `settings.max_gates` makes no model call.
    Its `not_run` verdict names the cap, and comes after the verdicts of the gates that ran.
    `runs` collects when each gate that ran did, and what its model calls used.
    """
    changed_paths_tuple = tuple(change.changed_paths)
    judge_gates = by_priority(
        [
            gate
            for gate in spec.gates
            if isinstance(gate, JudgeGate)
            and (not gate.when_changed or matched_changed_paths(gate.when_changed, changed_paths_tuple))
        ]
    )
    if not judge_gates:
        return []
    skipped: list[JudgeVerdict] = []
    overflow = judge_gates[settings.max_gates :]
    if overflow:
        over_the_cap = (
            f"{len(judge_gates)} judge gates applied, over the limit of {settings.max_gates} one run evaluates."
        )
        if settings.max_gates < _HOOK_JUDGE_MAX_GATES_CEILING:
            over_the_cap += (
                f" Raise it with --max-judges or OTARI_HOOK_MAX_JUDGES, up to {_HOOK_JUDGE_MAX_GATES_CEILING}."
            )
        else:
            over_the_cap += " That is the highest limit allowed."
        skipped = [JudgeVerdict(gate_id=gate.id, outcome="not_run", reasoning=over_the_cap) for gate in overflow]
        click.echo(
            f"otari: {over_the_cap} Skipping the lowest priority: {', '.join(gate.id for gate in overflow)}.",
            err=True,
        )
        judge_gates = judge_gates[: settings.max_gates]

    # None (collection genuinely failed: no HEAD, git missing, a timeout) is
    # kept distinct from "" (collected, and there is none) until the loop
    # below: collapsing them here sends the model a diff-less prompt
    # indistinguishable from a real empty one, and a model asked to judge a
    # change it cannot see can still say "pass".
    diff = _hook_collect_diff(change.repo_root, change.diff_range)
    diff_collection_failed = diff is None
    diff = diff or ""
    extract_transcript = (
        _hook_extract_codex_judge_transcript if settings.harness == "codex" else _hook_extract_judge_transcript
    )
    transcript = extract_transcript(Path(change.transcript_path)) if change.transcript_path else ""
    if len(transcript) > _HOOK_JUDGE_MAX_TRANSCRIPT_CHARS:
        click.echo(
            f"otari: transcript is {len(transcript):,} characters, over the "
            f"{_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS:,} limit; judge gates will see only the most recent that many.",
            err=True,
        )
        # Tail, not head: the most recent turns are the ones that produced
        # the change under judgment, the same "keep what's still relevant"
        # tradeoff _bound_commands_for_submission makes by dropping the
        # oldest commands first.
        transcript = transcript[-_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS:]

    # One deadline for the whole run, computed once, not a fresh budget per
    # gate: see _HOOK_JUDGE_TOTAL_BUDGET_SECONDS for why a per-call cap alone
    # does not bound the total, and why that total must stay under Claude
    # Code's own outer hook timeout.
    deadline = time.monotonic() + _HOOK_JUDGE_TOTAL_BUDGET_SECONDS

    def run_one(gate: JudgeGate) -> JudgeVerdict:
        # Logged before the call, not after: a hung or killed model-CLI
        # invocation must still show up in the audit trail rather than
        # silently vanishing along with the process that would have logged
        # its outcome.
        _hook_log_judge_call(change.repo_root, gate.id, "invoking")
        started_ns = time.time_ns()
        usage: list[ModelUsage] = []
        if diff_collection_failed:
            # No model call at all: a diff this gate cannot see is not
            # evidence to judge against, and every other pre-flight failure
            # here (no configured judge_cli found on PATH, an exhausted time
            # budget) already reports "error" without one either.
            outcome, reasoning = "error", "could not collect the diff to judge"
        else:
            judge_cli = (
                gate.judge_cli
                or settings.cli_override
                or _JUDGE_CLI_DEFAULT_BY_HARNESS.get(settings.harness, ("claude",))
            )
            outcome, reasoning = _hook_run_judge(
                gate.rubric,
                diff,
                transcript,
                judge_cli=judge_cli,
                model=settings.model,
                deadline=deadline,
                dry_run=settings.dry_run,
                usage=usage,
            )
        if runs is not None:
            runs[gate.id] = _GateRun(started_ns, time.time_ns(), _usage_by_model(usage))
        _hook_log_judge_call(change.repo_root, gate.id, outcome, detail=reasoning if settings.dry_run else None)
        return JudgeVerdict(gate_id=gate.id, outcome=cast(_VerdictOutcome, outcome), reasoning=reasoning)

    with ThreadPoolExecutor(max_workers=min(len(judge_gates), _HOOK_GATE_MAX_WORKERS)) as executor:
        return [*executor.map(run_one, judge_gates), *skipped]


# A verifier script is expected to run a deterministic local check rather than
# a model call, so this is bounded well under _HOOK_JUDGE_TIMEOUT_SECONDS
# while still leaving headroom for slower repo checks (such as architecture
# checks at ~24-32s). Kept strictly below _HOOK_CHECK_TOTAL_BUDGET_SECONDS so
# one hung verifier cannot spend the whole event budget on its own.
_HOOK_CHECK_TIMEOUT_SECONDS = 60

# Each verifier gate costs one subprocess run, not a near-instant pattern
# match, so an unbounded gate count must not turn one Stop event into
# unbounded wall-clock.
_HOOK_CHECK_MAX_GATES_PER_RUN = 20

# One shared elapsed-time budget across every verifier gate in one run,
# the same shape _HOOK_JUDGE_TOTAL_BUDGET_SECONDS takes, scaled down for the
# same reason _HOOK_CHECK_TIMEOUT_SECONDS is: verifier scripts are expected
# to run in seconds, not minutes, and this budget still has to leave margin
# under Claude Code's own 600s Stop-hook default alongside whatever judge
# gates already claimed out of that same 600s in this run. Set above
# _HOOK_CHECK_TIMEOUT_SECONDS (120s vs 60s) so the per-script cap can bind
# and later waves still have budget if one verifier hits its 60s limit.
_HOOK_CHECK_TOTAL_BUDGET_SECONDS = 120

# What a verifier writes to stdout is unbounded, so the detail it carries
# into its verdict is bounded here, the same way a judge gate's reasoning is.
_HOOK_MAX_CHECK_DETAIL_LENGTH = 4_096


class _VerifierScope(NamedTuple):
    """Where a verifier gate's script path resolves, and the directory the script must stay inside.

    `base_label` and `boundary_label` are the display forms of the two paths.
    `origin` is who owns the gate, which decides whether a symlink may lead out of `boundary`.
    """

    base: Path
    boundary: Path
    base_label: str
    boundary_label: str
    origin: GuardrailOrigin


def _verifier_scope(repo_root: Path, origin: GuardrailOrigin) -> _VerifierScope:
    """The scope of a verifier script: the repo root for a repo gate, `~/.otari/verifiers/` for a user-level gate."""
    if origin is GuardrailOrigin.USER:
        home = Path.home()
        return _VerifierScope(home, home / USER_VERIFIER_DIR, "~/", f"~/{USER_VERIFIER_DIR}/", origin)
    return _VerifierScope(repo_root, repo_root, "", "the repo root", origin)


def _verifier_scopes(origins: Mapping[str, GuardrailOrigin], guardrail_root: Path) -> dict[str, _VerifierScope]:
    """Return each gate's verifier scope by gate ID, for a guardrail whose repo files live in `guardrail_root`."""
    return {gate_id: _verifier_scope(guardrail_root, origin) for gate_id, origin in origins.items()}


# NOTE: Without POSIX file ownership (Windows), a user-level verifier's target must stay inside its boundary.
_HAS_FILE_OWNERS = hasattr(os, "getuid")


class _VerifierRefusedError(Exception):
    """A verifier script that its scope's rules refuse to run."""


def _outside_boundary(scope: _VerifierScope, verifier: str) -> _VerifierRefusedError:
    return _VerifierRefusedError(f"verifier {verifier!r} resolves outside {scope.boundary_label}")


def _resolve_verifier(scope: _VerifierScope, verifier: str) -> Path:
    """Return the script `verifier` names, or raise `_VerifierRefusedError` when the scope refuses it.

    A repo gate's script must resolve inside the repo, because a cloned repo is less trusted than its user.
    A user-level gate's path must stay inside `~/.otari/verifiers/` before any symlink is followed.
    This lets the user link a script in from a dotfiles checkout.
    The target must be a regular file that the user owns and that group and others cannot write.
    """
    if scope.origin is GuardrailOrigin.USER:
        return _resolve_user_verifier(scope, verifier)
    script_path = (scope.base / verifier).resolve()
    if not script_path.is_relative_to(scope.boundary.resolve()):
        raise _outside_boundary(scope, verifier)
    return script_path


def _resolve_user_verifier(scope: _VerifierScope, verifier: str) -> Path:
    boundary = Path(os.path.normpath(scope.boundary))
    path = Path(os.path.normpath(scope.base / verifier))
    if not path.is_relative_to(boundary):
        raise _outside_boundary(scope, verifier)
    target = path.resolve()
    subject = f"verifier {verifier!r}" if target == path else f"verifier {verifier!r} resolves to {target}, which"
    if not _HAS_FILE_OWNERS and not target.is_relative_to(boundary.resolve()):
        raise _VerifierRefusedError(f"{subject} is outside {scope.boundary_label}")
    try:
        status = target.stat()
    except FileNotFoundError:
        raise _VerifierRefusedError(f"{subject} does not exist") from None
    except OSError as exc:
        raise _VerifierRefusedError(f"{subject} cannot be checked: {exc.strerror or exc}") from exc
    if not stat.S_ISREG(status.st_mode):
        raise _VerifierRefusedError(f"{subject} is not a regular file")
    if not _HAS_FILE_OWNERS:
        return target
    # NOTE: Only the target file is checked, not the directories above it.
    if status.st_uid != os.getuid():
        raise _VerifierRefusedError(f"{subject} is owned by another user")
    if status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise _VerifierRefusedError(f"{subject} is writable by group or others")
    return target


def _hook_run_check_verifier(
    repo_root: Path, verifier: str, *, scope: _VerifierScope, deadline: float
) -> tuple[str, str]:
    """Run one verifier gate's verifier script; return (outcome, detail).

    The exit-code contract is fixed, not something a caller or this command
    decides: 0 is "pass", 1 is "fail", anything else -- a different exit
    code, a crash, a missing or non-executable script -- is "error". This is
    what lets `enforcement: required` genuinely block for this gate type,
    unlike `judge`: the contract is reproducible, not a model's opinion.

    Before it runs, `verifier` is resolved against `scope.base` and checked by `_resolve_verifier`.
    The policy parser rejects an absolute path, but a relative path can still climb out with enough `..` segments.
    The scope can lie outside `repo_root`, as a user-level gate's `~/.otari/verifiers/` does.

    No sandboxing beyond that check, and no guard requiring the script to
    predate the diff under check, deliberately: see VerifierGate's own
    docstring and cli/docs/agent-guardrails.md for why. `cwd` is the repo root, so a
    verifier that wants to inspect the working tree (`git diff`, `git
    status`, a plain file scan) can do so exactly the way a Makefile target
    or a pre-commit hook already checked into the repo would.

    Captured stdout, capped at `_HOOK_MAX_CHECK_DETAIL_LENGTH`, is the
    verdict's detail regardless of outcome; stderr is not read, since the
    wire contract has no separate slot for it and stdout is what a verifier
    author is expected to write the human-readable reason to. It is decoded
    as UTF-8 with `errors="replace"` for the same reason
    `_hook_collect_diff` does it: a verifier that echoes a tracked file's
    own bytes can emit something that is not valid UTF-8, and strict
    decoding raises `UnicodeDecodeError` from inside `subprocess` itself,
    which would escape this function and take every other gate in the
    policy down with it.

    The verifier leads a process group of its own (`start_new_session`) so
    that the timeout reaches its descendants too. Stopping the verifier alone
    leaves anything it backgrounded running, still holding the stdout and
    stderr pipes it inherited, past both this call's cap and the whole run's
    shared budget; on a platform whose timeout cleanup reads those pipes
    (Windows) that is a hang, and everywhere it is at least an orphan the
    gate spawned and never reclaimed.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "error", "check time budget exhausted before this verifier could run"

    try:
        script_path = _resolve_verifier(scope, verifier)
    except _VerifierRefusedError as exc:
        return "error", str(exc)

    if not script_path.is_file():
        return "error", f"verifier {verifier!r} does not exist"

    timeout = min(_HOOK_CHECK_TIMEOUT_SECONDS, remaining)
    try:
        process = subprocess.Popen(  # noqa: S603 - no shell, resolved path checked against its scope above
            [str(script_path)],
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
    except OSError as exc:
        # A script that is not executable, has no shebang, or does not exist
        # by the time exec actually runs (a race after the is_file() check
        # above) all raise OSError here rather than letting a crashed
        # subprocess look any different from a script that genuinely ran
        # and exited nonzero.
        return "error", f"could not run verifier {verifier!r}: {exc}"

    with process:
        try:
            stdout, _stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _hook_kill_process_group(process)
            process.communicate()
            return "error", f"verifier did not respond within {timeout:.0f}s"

    detail = stdout[:_HOOK_MAX_CHECK_DETAIL_LENGTH]
    if process.returncode == 0:
        return "pass", detail
    if process.returncode == 1:
        return "fail", detail
    return "error", detail or f"verifier exited with status {process.returncode}"


def _hook_kill_process_group(process: subprocess.Popen[str]) -> None:
    """SIGKILL a timed-out verifier along with anything it left running.

    The verifier was started in a session of its own, so one `killpg` reaches
    a background child too, which is the point: `process.kill()` alone leaves
    such a child running with the captured pipes still open. SIGKILL, not
    SIGTERM, because a verifier that ignored the deadline has already had its
    chance to exit. Falls back to killing the verifier alone where there are
    no process groups (Windows) or where the group is already gone.
    """
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        return
    except (AttributeError, OSError):
        pass
    try:
        process.kill()
    except OSError:
        pass


def _hook_collect_check_verdicts(
    spec: PolicySpec,
    repo_root: Path,
    changed_paths: list[str],
    scopes: Mapping[str, _VerifierScope],
    runs: dict[str, _GateRun] | None = None,
) -> list[CheckVerdict]:
    """Run every applicable verifier gate's verifier locally; return check_results.

    `scopes` says, per gate ID, where its script is looked up.
    Every script runs with `repo_root` as its working directory.

    Structured exactly like `_hook_collect_judge_verdicts`, and reads its
    gates off the same already-parsed policy the caller evaluates below.

    A gate with `when_changed` is skipped locally, before ever running its
    verifier, when none of `changed_paths` matches its globs
    (`domain.evaluators.matched_changed_paths`, the same grammar
    `evaluate_verifier`'s own applicability check uses server-side): the
    same local optimization `_hook_collect_judge_verdicts` already applies to
    a judge gate's own `when_changed`. A gate with no `when_changed` at all
    keeps its unconditional, every-Stop-event behavior.

    Verifiers run concurrently too, the same `ThreadPoolExecutor`/
    `_HOOK_GATE_MAX_WORKERS` shape `_hook_collect_judge_verdicts` uses and for
    the same reason (see that function's own docstring); `_hook_run_check_verifier`
    already runs each verifier in its own subprocess with its own timeout, so
    nothing here needs a lock the way judge gates' shared audit log does.
    This does shift a real assumption onto verifier authors, though: two or
    more `verifier` gates applicable to the same Stop event now run at
    the same time against the same working tree, not one after another, so a
    verifier that is not safe under that (one that writes to a fixed
    temporary path another verifier might also use, or that mutates the
    working tree itself rather than only reading it, e.g. `git stash`) can
    now race in a way it could not before this build. `.otari/verifiers/`
    in this repo only ever reads the tree (`git status`/`git diff`, a file
    scan), which is safe under concurrency for free; a verifier that needs to
    write should not assume it is the only one running.

    `runs` collects when each verifier ran.
    """
    changed_paths_tuple = tuple(changed_paths)
    check_gates = by_priority(
        [
            gate
            for gate in spec.gates
            if isinstance(gate, VerifierGate)
            and (not gate.when_changed or matched_changed_paths(gate.when_changed, changed_paths_tuple))
        ]
    )
    if not check_gates:
        return []
    if len(check_gates) > _HOOK_CHECK_MAX_GATES_PER_RUN:
        skipped = [gate.id for gate in check_gates[_HOOK_CHECK_MAX_GATES_PER_RUN:]]
        click.echo(
            f"otari: {len(check_gates):,} verifier gates in this guardrail, over the "
            f"{_HOOK_CHECK_MAX_GATES_PER_RUN:,} limit; skipping the lowest priority: {', '.join(skipped)}.",
            err=True,
        )
        check_gates = check_gates[:_HOOK_CHECK_MAX_GATES_PER_RUN]

    # One deadline for the whole run, computed once, not a fresh budget per
    # gate: see _HOOK_CHECK_TOTAL_BUDGET_SECONDS for why a per-call cap alone
    # does not bound the total.
    deadline = time.monotonic() + _HOOK_CHECK_TOTAL_BUDGET_SECONDS

    def run_one(gate: VerifierGate) -> CheckVerdict:
        started_ns = time.time_ns()
        outcome, detail = _hook_run_check_verifier(repo_root, gate.verifier, scope=scopes[gate.id], deadline=deadline)
        if runs is not None:
            runs[gate.id] = _GateRun(started_ns, time.time_ns())
        return CheckVerdict(gate_id=gate.id, outcome=cast(_VerdictOutcome, outcome), detail=detail)

    with ThreadPoolExecutor(max_workers=min(len(check_gates), _HOOK_GATE_MAX_WORKERS)) as executor:
        return list(executor.map(run_one, check_gates))


# When this process began loading the CLI, set by the console script, so a check's
# report counts the hook's own startup. A command invoked in process has none.
_process_loaded_ns: int | None = None


def time_checks_from(loaded_ns: int) -> None:
    global _process_loaded_ns  # noqa: PLW0603 - set once, by the console script, before any command runs
    _process_loaded_ns = loaded_ns


def _stdin_is_a_terminal() -> bool:
    """Whether this process was typed at, rather than piped a hook payload.

    A named function rather than an inline `sys.stdin.isatty()` so a test can
    choose which of the two it is: `CliRunner` swaps `sys.stdin` out for the
    duration of a call, so patching the stream itself never reaches the check.

    Answers False for a stdin that is closed or absent rather than raising.
    Both cases raise again on the `json.load` below, which this command
    already fails open on, and that is the behavior to keep: asking the
    question earlier must not turn a quiet no-op into a traceback.
    """
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except ValueError:
        return False


_JUDGE_GATE_CAP = click.IntRange(1, _HOOK_JUDGE_MAX_GATES_CEILING)

_MAX_JUDGES_HELP = "Maximum judge gates one run evaluates, highest priority first. The rest are skipped."

_max_judges_option = click.option(
    "--max-judges",
    envvar="OTARI_HOOK_MAX_JUDGES",
    type=_JUDGE_GATE_CAP,
    default=_HOOK_JUDGE_DEFAULT_MAX_GATES,
    show_default=True,
    help=_MAX_JUDGES_HELP,
)


def _hook_report(
    payload: Mapping[str, Any],
    *,
    harness: str,
    moment: str,
    guardrail: _LoadedGuardrail,
    results: tuple[GateResult, ...],
    started_ns: int,
    runs: Mapping[str, _GateRun],
    evaluated_ns: int,
    evidence: str | None,
) -> None:
    """Queue this check's gates for the agent's session on its Otari server; see `otari_agent.report`.

    A judge or verifier gate is timed by its own run. Any other gate is timed
    from `started_ns` to `evaluated_ns`, since what it waits on is the hook
    starting and reading the evidence.

    Never raises: a report that cannot be made must not change the verdict.
    """
    try:
        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            return

        def origin(gate_id: str) -> str:
            return "user" if guardrail.origins.get(gate_id) is GuardrailOrigin.USER else "repo"

        definition = bounded(
            GateDefinition(
                gate_id=gate.id,
                gate_type=gate.type,
                enforcement=gate.enforcement,
                origin=origin(gate.id),
                runs=tuple(gate.runs),
                message=gate.message,
            )
            for gate in guardrail.spec.gates
        )
        types = {gate.gate_id: gate.gate_type for gate in definition}
        content = reports_content(os.environ)
        gates = tuple(
            GateReport(
                gate_id=result.gate_id,
                gate_type=types.get(result.gate_id, "unknown"),
                origin=origin(result.gate_id),
                enforcement=result.enforcement,
                outcome=result.outcome.value,
                blocked=result.enforcement == "required" and result.outcome.is_blocking,
                started_ns=run.started_ns if (run := runs.get(result.gate_id)) else started_ns,
                ended_ns=run.ended_ns if run else evaluated_ns,
                usage=run.usage if run else (),
                detail=result.detail if content else None,
            )
            for result in results
            if result.outcome is not Outcome.NOT_APPLICABLE
        )
        tool_call_id = payload.get("tool_use_id") if payload.get("hook_event_name") == "PreToolUse" else None
        tool_name = payload.get("tool_name") if tool_call_id else None
        enqueue(
            CheckReport(
                harness=harness,
                session_id=session_id,
                moment=moment,
                policy_digest=definition_digest(definition),
                started_ns=started_ns,
                gates=gates,
                tool_call_id=tool_call_id if isinstance(tool_call_id, str) else None,
                tool_name=tool_name if isinstance(tool_name, str) else None,
                evidence=evidence if content else None,
            ),
            os.environ,
            definition=definition,
        )
    except Exception:  # noqa: BLE001, S110 - reporting is best-effort by design
        pass


def _hook_judge_gate_cap(raw: str | None) -> tuple[int, str | None]:
    """Read the hook's judge gate cap, and a notice for the person when the value is not a valid cap.

    A value outside the cap's range runs the default rather than failing,
    because both harnesses read the hook's usage error as a block.
    """
    if raw is None:
        return _HOOK_JUDGE_DEFAULT_MAX_GATES, None
    try:
        # NOTE: click types IntRange as converting an int, but it parses a command-line string as well.
        return int(_JUDGE_GATE_CAP.convert(raw, None, None)), None  # type: ignore[arg-type]
    except click.BadParameter as exc:
        return (
            _HOOK_JUDGE_DEFAULT_MAX_GATES,
            f"ignored the judge gate cap {raw!r} ({exc.message.rstrip('.')}); "
            f"running at most {_HOOK_JUDGE_DEFAULT_MAX_GATES}.",
        )


class _HookGroup(click.Group):
    """Hook command group that lazy-loads `setup` so PreToolUse invocations skip setup helpers."""

    def list_commands(self, ctx: click.Context) -> list[str]:
        return sorted(set(super().list_commands(ctx)) | {"setup"})

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name == "setup" and "setup" not in self.commands:
            from otari_agent._hook_setup import hook_setup  # noqa: PLC0415

            self.add_command(hook_setup, "setup")
        return super().get_command(ctx, cmd_name)


@click.group(
    cls=_HookGroup,
    name="hook",
    invoke_without_command=True,
    short_help="Agent Guardrails callback; register it with `otari hook setup`.",
)
@click.option(
    "--harness",
    type=click.Choice(["claude-code", "codex", "pi"]),
    default="claude-code",
    show_default=True,
    help="Agent integration sending this callback.",
)
@click.option(
    "--repo-only",
    is_flag=True,
    default=False,
    help=f"Enforce this repo's guardrail alone, leaving out your own in {GuardrailOrigin.USER.directory}.",
)
# Accepted and ignored, not rejected. A hook registered by an older `otari
# hook setup` still passes `--api-key <value>` on every tool call, and Click
# exits 2 on an option it does not know, which both supported harnesses read
# as "block". Rejecting these would turn an upgrade into an agent that cannot
# act at all until its registration is refreshed, which is the one failure
# this command is built never to cause. Ignoring them evaluates the guardrail
# in process, which is what the credential was buying anyway. `otari hook
# setup` rewrites the stale command in place (_merge_hook_entry matches on
# the binary and "hook", before any flag), so a re-run clears them.
@click.option("--api-key", hidden=True, expose_value=False, help="Ignored; an older hook registration may pass it.")
@click.option("--url", hidden=True, expose_value=False, help="Ignored; an older hook registration may pass it.")
@click.option(
    "--config", "-c", hidden=True, expose_value=False, help="Ignored; an older hook registration may pass it."
)
@click.option(
    "--judge-model",
    envvar="OTARI_HOOK_JUDGE_MODEL",
    default=None,
    help=(
        f"Model the resolved judge CLI uses for a judge gate's model call. Defaults to "
        f"{_HOOK_JUDGE_DEFAULT_MODEL!r} when the resolved backend is claude, "
        f"{_HOOK_PI_JUDGE_DEFAULT_MODEL!r} through Otari when it is pi (billed to the pi-otari extension's "
        "Otari key); when it is codex, "
        "left unset (Codex's own default model applies) unless given explicitly here."
    ),
)
@click.option(
    "--judge-cli",
    envvar="OTARI_HOOK_JUDGE_CLI",
    default=None,
    callback=_parse_judge_cli,
    help=(
        "Comma-separated, ordered judge-gate CLI backend(s) to try (claude, codex, pi); the first one "
        "found on PATH is used. A gate's own judge_cli overrides this; with neither set, defaults to "
        "whichever CLI --harness itself implies."
    ),
)
@click.option(
    "--judge-dry-run",
    envvar="OTARI_HOOK_JUDGE_DRY_RUN",
    is_flag=True,
    default=False,
    help=(
        "Run every applicable judge gate's own logic (policy parse, when_changed filtering, "
        "diff/transcript collection) but skip the real `claude -p` call, logging what would have "
        "run instead. For measuring how often a judge gate would fire before spending real model calls."
    ),
)
# A string, not the range `validate` and `check` enforce, for the same reason
# as the ignored options above: Click exits 2 on a bad value.
@click.option(
    "--max-judges",
    envvar="OTARI_HOOK_MAX_JUDGES",
    default=None,
    help=(
        f"{_MAX_JUDGES_HELP} Defaults to {_HOOK_JUDGE_DEFAULT_MAX_GATES}, at most "
        f"{_HOOK_JUDGE_MAX_GATES_CEILING}. Any other value runs the default, with a notice."
    ),
)
# What `otari receipts on` registers: the session's repository and branch are reported and no guardrail is read,
# so turning receipts on never starts enforcing a guardrail in a repository that did not register the hook.
@click.option("--task-only", is_flag=True, default=False, hidden=True)
@click.pass_context
def hook(
    ctx: click.Context,
    harness: str,
    repo_only: bool,
    task_only: bool,
    judge_model: str | None,
    judge_cli: tuple[str, ...] | None,
    judge_dry_run: bool,
    max_judges: str | None,
) -> None:
    """The callback a coding agent invokes. Run `otari hook setup` to register it.

    Reads one JSON hook payload on stdin, collects the evidence that payload
    carries (a PreToolUse call's own target path, or a Stop event's Git
    status), and checks it in process against this repository's guardrail.
    The user's own guardrail in `~/.otari/` composes with it, unless
    `--repo-only` leaves it out.
    No server and no credential are involved. See https://github.com/mozilla-ai/otari/blob/main/cli/docs/agent-guardrails.md.

    `--repo-only` is for a person whose own rules do not suit one repository.
    It means what it does on `otari guardrails validate`, so a dry run there
    agrees with this. Pass it to `otari hook setup` rather than editing the
    settings file: a later `setup` run rewrites the registered command, keeping
    `--repo-only` and dropping any other flag added by hand.

    Exit code is this harness's own protocol, not otari policy check's:
    Claude Code's and Codex's PreToolUse and Stop hooks both take 0 (proceed)
    or 2 (block, stderr shown to the agent). Never blocks on a problem that is
    not a required gate failing: a missing or malformed guardrail exits 0,
    and says so where both the person and the agent can see it.

    `--harness` picks which payload and transcript shape is expected, and
    which tool names are read as an edit rather than a command. Codex's own
    Code Mode wraps shell and apply_patch calls in a JS snippet rather than
    naming one tool, and its PreToolUse dispatch does not yet cover that
    surface at all (openai/codex#23411), so a `path` or `command` gate scoped
    to `PreToolUse` will not see a Code Mode edit until upstream fixes that;
    `Stop`'s own Git-status fallback and transcript scan still do.

    A group, not a plain command, so `otari hook setup` can live alongside
    it: invoked with no subcommand (the shape every existing settings file
    already calls), it runs the callback above unchanged.
    """
    if ctx.invoked_subcommand is not None:
        return

    if os.environ.get(_HOOK_NESTED_ENV):
        return

    # Typed at a terminal rather than piped in by a harness. The `json.load`
    # below would block on an empty stdin with no prompt and no output, which
    # is what a person exploring the CLI hits first: `otari hook` is the only
    # thing `otari --help` says about Agent Guardrails, and running it hangs.
    if _stdin_is_a_terminal():
        click.echo(ctx.get_help())
        click.echo(
            "\nA coding agent invokes this with a hook payload on stdin; it is not run by hand. "
            "Run `otari hook setup` to register it in this repository."
        )
        return

    started_ns = _process_loaded_ns or time.time_ns()
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return
    if not isinstance(payload, dict):
        return

    event = payload.get("hook_event_name")
    repo = Path(payload.get("cwd") or Path.cwd())
    root = _hook_find_repo_root(repo)
    if root is None:
        return
    report_task(payload, harness, root, os.environ)
    if task_only:
        return

    guardrail_files = _hook_guardrail_files(root, repo_only=repo_only)
    if not guardrail_files:
        # Silence is right for a repo that never had a guardrail, and wrong for
        # one whose guardrail this build stopped finding; see
        # `_guardrail_moved_notice`.
        moved = _guardrail_moved_notice(root)
        if moved is not None:
            _hook_not_enforcing(moved)
        return
    # This holds a notice when only one side of the guardrail loaded, or a
    # setting was ignored. The verdict exits at the end report it. The other
    # exits report nothing, or report that no gate is enforced at all.
    load_notice: str | None = None
    command_notices: list[str] = []
    try:
        guardrail = _hook_load_guardrail(guardrail_files, root)
    except (GuardrailReadError, PolicyError) as exc:
        # Fail-open, like every other collection failure in this command: a
        # guardrail this build cannot load must not exit nonzero and block the
        # turn on its own malformedness. Said visibly, though, because
        # composing several files puts this state within reach of a file
        # somebody else added rather than only the one you just edited.
        failed_name = _composed_guardrail_id(guardrail_files, root)
        fallback = _hook_load_one_origin(guardrail_files, root)
        if fallback is None:
            _hook_not_enforcing(f"could not load {failed_name} ({exc}); no gate is being enforced.")
            return
        loaded_origin, guardrail = fallback
        load_notice = (
            f"could not load {failed_name} ({exc}); only the gates in {loaded_origin.directory} are being enforced."
        )
    guardrail_name = guardrail.name
    spec = guardrail.spec

    paths: list[str] = []
    # `[]`, not None, by default: PreToolUse's edit-tool branch below leaves
    # this as `[]` on purpose, meaning "no command evidence for this call",
    # the same not_applicable-not-unknown contract every other command-less
    # event has always had. Only the Stop branch may set this to None, when
    # it collected no evidence at all rather than collecting and finding
    # nothing.
    commands: list[str] | None = []
    # "call" unless the Stop branch below really does collect the whole
    # session: this is what tells the evaluator which command-evidence gates
    # can resolve at all, rather than leaving each to guess from an empty list.
    command_scope: EvidenceScope = "call"
    # Which moment the submitted paths were read at, the counterpart to a
    # gate's own `runs`. Set in every branch below that submits a path list;
    # run_policy_check refuses a path list without one, because a gate cannot
    # otherwise tell a PreToolUse call from a Stop event on a clean tree, nor
    # a path about to be read from one about to be written.
    path_source: RunsAt | None = None
    # None, not [], by default: a PreToolUse call has neither a full diff nor
    # a finished transcript to judge against yet, and never runs
    # _hook_collect_judge_verdicts at all, so submitting None (rather than an
    # empty list, which would mean "ran judge gates, found none applicable")
    # is what resolves every judge gate not_applicable on PreToolUse instead
    # of unknown (see check_policy's own judge_results, evaluate_judge). Only
    # the Stop branch below ever reassigns this, to a real (possibly empty)
    # list.
    judge_results: list[JudgeVerdict] | None = None
    # None, not [], by default, for exactly the same reason judge_results is:
    # a PreToolUse call has no finished session for a verifier to check yet,
    # and never runs _hook_collect_check_verdicts at all, so submitting None
    # resolves every verifier gate not_applicable rather than the
    # unknown a caller that does run verifier gates but is missing one
    # gets (see check_policy's own check_results, evaluate_verifier).
    # Only the Stop branch below ever reassigns this.
    check_results: list[CheckVerdict] | None = None
    runs: dict[str, _GateRun] = {}
    # When the evidence was in hand, where judges and verifiers ran after it.
    evidence_ns: int | None = None
    if event == "PreToolUse":
        tool_name = payload.get("tool_name", "")
        tool_input = payload.get("tool_input") or {}
        command_fields = _HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS.get(harness, _HOOK_COMMAND_TOOL_FIELDS)
        is_apply_patch = harness == "codex" and tool_name == _CODEX_PATCH_TOOL_NAME
        # A tool call is an edit, a read or a shell command, never more than
        # one, so at most one of these evidence lists is ever populated per
        # call.
        edit_fields = _PI_EDIT_TOOL_PATH_FIELDS if harness == "pi" else _HOOK_EDIT_TOOL_PATH_FIELDS
        read_fields = _PI_READ_TOOL_PATH_FIELDS if harness == "pi" else _HOOK_READ_TOOL_PATH_FIELDS
        path_field = None if is_apply_patch else edit_fields.get(tool_name)
        read_field = read_fields.get(tool_name)
        command_field = command_fields.get(tool_name)
        if is_apply_patch:
            # apply_patch carries no bare file_path the way Edit/Write do:
            # tool_input["command"] is the whole patch envelope, one or more
            # files named on its own header lines.
            patch_text = tool_input.get("command")
            if not patch_text:
                return
            # An apply_patch header names its target relative to the tool
            # call's own working directory, unlike Edit/Write's
            # always-absolute file_path; _hook_evidence_paths anchors both
            # shapes on `repo` and submits each target's lexical and resolved
            # spellings, one header at a time.
            resolved_paths = [
                candidate
                for patch_path in _hook_extract_patch_paths(patch_text)
                for candidate in _hook_evidence_paths(patch_path, repo, root)
            ]
            if not resolved_paths:
                return
            paths = list(dict.fromkeys(resolved_paths))
            path_source = "pre_tool_use.edit_target"
        elif path_field:
            target = _hook_pi_normalize_path(tool_input.get(path_field), harness)
            if not target:
                return
            paths = _hook_evidence_paths(target, repo, root)
            if not paths:
                return  # Outside the repo under both spellings: nothing a policy can name.
            path_source = "pre_tool_use.edit_target"
        elif read_field:
            target = _hook_pi_normalize_path(tool_input.get(read_field), harness)
            if not target:
                return
            # Collected exactly the way the edit branch above collects its
            # own target, and for a reason that bites harder here: the
            # symlinked-out-of-the-repo case _hook_evidence_paths exists to
            # close is the ordinary layout for the very file a read gate is
            # written about.
            paths = _hook_evidence_paths(target, repo, root)
            if not paths:
                return  # Outside the repo under both spellings: nothing a policy can name.
            path_source = "pre_tool_use.read_target"
        elif command_field:
            command = tool_input.get(command_field)
            if not isinstance(command, str) or not command:
                return
            # Pieces, not a truncated head: the evaluator raises on an oversize
            # command, which fails the whole check open, and cutting the tail
            # lets a forbidden command after a long heredoc through.
            commands = _prepare_hook_commands([command], spec, report_notice=command_notices.append)
            path_source = "pre_tool_use.command"
        else:
            return  # A tool this harness integration does not check yet.
    elif event == "Stop":
        collected = _hook_collect_changed_paths(root)
        if collected is None:
            _hook_not_enforcing("could not read Git state; no gate is being enforced.")
            return
        paths = collected
        path_source = "stop.working_tree"

        # transcript_path is the session's JSONL transcript on disk (each
        # harness's own name/format for it). Absent, or unreadable, submits
        # None rather than `[]`: `[]` means "collected, and there is none",
        # which would let a required command/command_if_changed gate
        # read a failed collection as a clean pass instead of the unresolved
        # `unknown` it actually is (see cli/docs/agent-guardrails.md).
        transcript_path = payload.get("transcript_path")
        if harness == "pi":
            # pi's session file is not Claude-format, so it is never parsed
            # here (nor handed to the judge gates as a transcript): the
            # extension sends the session's commands as `bash_commands`.
            transcript_path = None
            bash_commands = payload.get("bash_commands")
            commands = (
                list(bash_commands)
                if isinstance(bash_commands, list) and all(isinstance(c, str) for c in bash_commands)
                else None
            )
        else:
            collect_transcript_commands = (
                _hook_collect_codex_transcript_commands if harness == "codex" else _hook_collect_transcript_commands
            )
            commands = collect_transcript_commands(Path(transcript_path)) if transcript_path else None
        command_scope = "session"
        if commands:
            # Same preparation as a PreToolUse command, per transcript command:
            # a long heredoc anywhere in the session is past the per-command
            # cap, and one oversize entry would otherwise fail the whole check
            # open.
            commands = _prepare_hook_commands(commands, spec, report_notice=command_notices.append)

        max_gates, cap_notice = _hook_judge_gate_cap(max_judges)
        if cap_notice is not None:
            load_notice = cap_notice if load_notice is None else f"{load_notice}; {cap_notice}"
        evidence_ns = time.time_ns()
        judge_results = _hook_collect_judge_verdicts(
            spec,
            _JudgedChange(repo_root=root, changed_paths=paths, transcript_path=transcript_path),
            _JudgeSettings(
                model=judge_model,
                dry_run=judge_dry_run,
                harness=harness,
                cli_override=judge_cli,
                max_gates=max_gates,
            ),
            runs,
        )
        check_results = _hook_collect_check_verdicts(spec, root, paths, _verifier_scopes(guardrail.origins, root), runs)
    else:
        return  # An event this harness integration does not check yet.

    # Evaluated in process against the guardrail this repository (and the
    # user's own `~/.otari/`) declares: no server, no credential, no network.
    evaluating_ns = time.time_ns()
    try:
        check_result = check_policy(
            spec,
            paths=paths,
            commands=commands,
            path_source=path_source,
            command_scope=command_scope,
            judge_results=judge_results,
            check_results=check_results,
            max_command_length=None,
        )
    except PolicyCheckError as exc:
        _hook_not_enforcing(
            "\n".join([*command_notices, f"could not evaluate {guardrail_name} ({exc}); no gate is being enforced."])
        )
        return
    # What a tool call's check read; a Stop check reads the whole tree and session, which says nothing to a reader.
    evidence = None
    if event == "PreToolUse":
        evidence = "\n".join(commands or []) or ", ".join(dict.fromkeys(paths)) or None
    _hook_report(
        payload,
        harness=harness,
        # A Stop check runs working-tree and session gates together, so it is named for the event.
        moment="stop" if event == "Stop" else path_source or str(event),
        guardrail=guardrail,
        results=tuple(check_result.results),
        started_ns=started_ns,
        runs=runs,
        # Judges and verifiers ran before the evaluation, so the other gates' share
        # is the hook's own work before them, plus the evaluation.
        evaluated_ns=(evidence_ns or evaluating_ns) + time.time_ns() - evaluating_ns,
        evidence=evidence,
    )
    failing = [
        {
            "gate_id": gate_result.gate_id,
            "enforcement": gate_result.enforcement,
            "outcome": gate_result.outcome.value,
            "message": gate_result.message,
            "detail": gate_result.detail,
            "source": gate_result.source,
        }
        for gate_result in check_result.results
        if gate_result.outcome.value not in ("pass", "not_applicable")
    ]
    blocked = check_result.blocked

    # `failing` mirrors Outcome's own non-blocking set (types.py), not just
    # "pass": a future gate type's not_applicable is a clean result too, and
    # must not get reported here as something the caller needs to look at.
    if not failing:
        notices = [*command_notices, *([load_notice] if load_notice is not None else [])]
        if notices:
            _hook_not_enforcing("\n".join(notices))
        return

    summary = _failing_summary(failing)
    if load_notice is not None:
        summary += f"\n  ({load_notice})"
    if blocked:
        if command_notices:
            _hook_not_enforcing("\n".join(command_notices))
        # stop_hook_active is the harness's own signal that this Stop is
        # already the continuation a previous block forced. It matters because
        # Claude Code overrides a Stop hook that blocks eight times running
        # without progress, and then simply lets the turn end: a required gate
        # that quietly stops enforcing at the moment it is firing hardest is
        # worse than one that never fired, because the turn ends looking
        # clean. Exiting 0 here instead (the shape a hook with no fixable
        # failure wants) is not right for this one: every gate that can block
        # here is fixable, by running the required command or reverting the
        # forbidden change. So keep blocking, and say plainly that the block
        # is finite, so the agent spends the remaining attempts fixing the
        # gate or telling the user it cannot, rather than retrying blind.
        #
        # Codex's own retry cap (if it has a fixed one) has not been
        # confirmed against a real session the way Claude Code's has, so its
        # note names no specific number rather than guessing one.
        if payload.get("stop_hook_active"):
            repeat_note = (
                "\n  (already blocked once this turn; Claude Code overrides a Stop hook after 8 "
                "consecutive blocks, so fix this now or say why you cannot.)"
                if harness == "claude-code"
                else "\n  (already blocked once this turn; fix this now or say why you cannot.)"
            )
        else:
            repeat_note = ""
        click.echo(f"otari hook: blocked ({harness}, {event}):\n{summary}{repeat_note}", err=True)
        raise SystemExit(2)
    # An advisory gate failed but nothing required did: warn without
    # blocking. Checking `blocked` alone here would silently drop this,
    # since only a required failure can ever set it true. Exit 0 with a
    # plain stderr message is invisible: Claude Code only surfaces a
    # non-blocking hook's stderr in its own debug log, never in the
    # transcript. `systemMessage` on stdout is the documented field for a
    # visible, non-blocking hook message.
    message = f"otari hook: advisory warning(s) ({harness}, {event}):\n{summary}"
    if command_notices:
        notice_text = "\n".join(f"otari hook: {notice}" for notice in command_notices)
        click.echo(notice_text, err=True)
        message = f"{notice_text}\n{message}"
    output: dict[str, Any] = {"systemMessage": message}
    # A judge gate is advisory by construction: `domain/policy.py` rejects
    # `required` on one, so exit 2, the only path whose stderr Claude Code
    # feeds to the model, is a channel it can never take. Left at
    # `systemMessage` alone, a model's finding about the turn would reach
    # everyone except the one reader able to act on it, which is the whole
    # point of asking a model to review the turn in the first place. `Stop`'s
    # `additionalContext` lands in the transcript for the model to see on the
    # next turn without blocking this one, so a judge finding always takes it.
    # Only a judge finding: a deterministic gate whose author chose
    # `advisory` over `required` had the blocking channel available and
    # declined it, and keeps the quieter one they asked for.
    # `fail` alone, not everything `failing` holds: a judge gate also lands
    # there on `error` (its model call could not produce a verdict), on
    # `not_run` (it fell past the per-Stop cap) and on `unknown`, and in none
    # of those did a model actually review anything. Telling the agent a
    # rubric was not met when no rubric was evaluated invents a finding, and
    # the agent can do nothing about a judge that failed to run anyway: that
    # is the operator's problem, the same way a guardrail that stopped
    # loading is (see `_hook_not_enforcing`). The person still hears about
    # all four through `systemMessage`.
    judge_ids = {gate.id for gate in spec.gates if isinstance(gate, JudgeGate)}
    judge_failures = [gate for gate in failing if gate.get("gate_id") in judge_ids and gate.get("outcome") == "fail"]
    if judge_failures and event == "Stop":
        output["hookSpecificOutput"] = {
            "hookEventName": "Stop",
            "additionalContext": (
                "otari hook: a judge guardrail reviewed this turn and did not pass. It is advisory, "
                "so nothing was blocked; fix what it found, or say why it does not apply.\n"
                f"{_failing_summary(judge_failures)}"
            ),
        }
    click.echo(json.dumps(output))


def _guardrails_relative_to(path: Path, base: Path) -> str | None:
    """``path`` as a repo-relative POSIX string, or ``None`` when it is not under ``base``."""
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return None
