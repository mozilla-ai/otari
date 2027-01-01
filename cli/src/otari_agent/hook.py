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
from otari_agent.task_budget import hook_answer
from otari_agent.task_context import report_task

_VerdictOutcome = Literal["pass", "fail", "error"]

_HOOK_EDIT_TOOL_PATH_FIELDS = {"Edit": "file_path", "Write": "file_path", "NotebookEdit": "notebook_path"}

# Only Read: Grep and Glob return matching lines, and reading one line through a narrow pattern is
# the workaround a secret gate should allow.
_HOOK_READ_TOOL_PATH_FIELDS = {"Read": "file_path"}

_HOOK_COMMAND_TOOL_FIELDS = {"Bash": "command"}

# Codex Code Mode reports "code_mode_exec" with a freeform JS snippet, kept whole as the command;
# its PreToolUse dispatch is incomplete.
_HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS = {
    "claude-code": _HOOK_COMMAND_TOOL_FIELDS,
    "codex": {"Bash": "command", "code_mode_exec": "command", "exec": "command"},
    "pi": {"bash": "command"},
}

_PI_EDIT_TOOL_PATH_FIELDS = {"edit": "path", "write": "path"}
_PI_READ_TOOL_PATH_FIELDS = {"read": "path"}


# The Unicode spaces pi rewrites to a plain space in a tool's path (pi-coding-agent's utils/paths.ts).
_PI_PATH_UNICODE_SPACES = re.compile("[\u00a0\u2000-\u200a\u202f\u205f\u3000]")
# A shell-style drive path (`/c/...`, `/mnt/c/...`, `/cygdrive/c/...`) pi opens as `C:\...` on Windows.
_PI_WINDOWS_SHELL_PATH = re.compile(r"/(?:mnt/|cygdrive/)?([a-z])(?:/(.*))?", re.IGNORECASE | re.DOTALL)


def _hook_pi_normalize_path(target: Any, harness: str) -> Any:
    """Mirrors pi's `normalizePath`: Unicode spaces to plain, one leading `@` stripped, drive paths
    on Windows, `~` expanded, `file://` to path.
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


# apply_patch carries no bare file_path: `command` holds the whole patch and its paths are on the
# header lines.
_CODEX_PATCH_TOOL_NAME = "apply_patch"
# A rename is two lines, "*** Update File: <old>" then "*** Move to: <new>", neither alone naming
# where the file ends up.
_PATCH_HEADER_RE = re.compile(r"^\*\*\* (?:(?:Add|Update|Delete) File|Move to): (.+)$", re.MULTILINE)


def _hook_evidence_paths(target: str, repo: Path, root: Path) -> list[str]:
    """Lexical and resolved spellings are both submitted: resolving only let a `.env` symlinked
    outside the repo escape its glob (CWE-59).
    """
    requested = Path(target)
    # normpath, not resolve, keeps a link's own name; anchored to the call's `repo` so a relative
    # target does not resolve against this process's cwd.
    lexical = Path(os.path.normpath(requested if requested.is_absolute() else repo / requested))
    candidates = [
        relative
        for candidate, base in ((lexical, root), (lexical.resolve(), root.resolve()))
        if (relative := _guardrails_relative_to(candidate, base)) is not None
    ]
    return list(dict.fromkeys(candidates))


def _hook_extract_patch_paths(patch_text: str) -> list[str]:
    """A rename's "*** Move to:" line is matched with the preceding "Update File:" so gates scoped
    to either the old or new path see it.
    """
    seen: dict[str, None] = {}
    for match in _PATCH_HEADER_RE.finditer(patch_text):
        path = match.group(1).strip()
        if path:
            seen[path] = None
    return list(seen)


# A Stop event submits every command of the session, so this aggregate is reachable; left unbounded
# the evaluator raises and takes every gate down.
_HOOK_MAX_COMMANDS = 10_000
_HOOK_MAX_TOTAL_COMMAND_CHARS = 2_000_000
_HOOK_MAX_RAW_COMMAND_CHARS = 8_000_000


def _bound_commands_for_submission(
    commands: Iterable[str], phrases: tuple[str, ...], report_notice: Callable[[str], None]
) -> list[str] | None:
    """A dropped forbidden command would read as a false pass, so incomplete evidence is submitted
    as None and required command gates resolve unknown.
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


def _hook_is_repo_root(path: Path) -> bool:
    try:
        return (path / ".git").exists()
    except OSError:
        # Python 3.13 raises for a directory this user cannot search.
        return False


def _hook_find_repo_root(start: Path) -> Path | None:
    current = start.resolve()
    return next((path for path in (current, *current.parents) if _hook_is_repo_root(path)), None)


def _hook_target_repo_roots(target: str, repo: Path) -> list[Path]:
    """Every repository holding `target` by either its lexical or resolved spelling."""
    requested = Path(target)
    lexical = Path(os.path.normpath(requested if requested.is_absolute() else repo / requested))
    candidates: list[Path] = []
    seen: set[Path] = set()
    try:
        resolved_parents: tuple[Path, ...] = tuple(lexical.resolve().parents)
    except OSError:
        resolved_parents = ()
    for parent in (*lexical.parents, *resolved_parents):
        if not _hook_is_repo_root(parent):
            continue
        try:
            key = parent.resolve()
        except OSError:
            key = parent
        if key not in seen:
            seen.add(key)
            candidates.append(key)
    return candidates


def _hook_unrooted_evidence_paths(target: str, repo: Path) -> list[str]:
    """Evidence paths for a target outside any repository, so user-level `~/.otari/` gates still match."""
    relative = _hook_evidence_paths(target, repo, repo)
    if relative:
        return relative
    requested = Path(target)
    lexical = Path(os.path.normpath(requested if requested.is_absolute() else repo / requested))
    candidates = [lexical.as_posix().lstrip("/")]
    try:
        resolved = lexical.resolve().as_posix().lstrip("/")
    except OSError:
        resolved = ""
    if resolved and resolved not in candidates:
        candidates.append(resolved)
    return [c for c in candidates if c]


# `guardrails.yml` and `guardrails/` can coexist and the file composes first; `verifiers/` is a
# sibling of both, not inside either.
GUARDRAIL_FILE = ".otari/guardrails.yml"
GUARDRAIL_DIR = ".otari/guardrails"

# The only directory, relative to the home directory, that a user-level
# verifier gate may run a script from.
USER_VERIFIER_DIR = ".otari/verifiers"

_GUARDRAIL_SUFFIXES = frozenset({".yml", ".yaml"})

# Nothing reads this old path; it exists to say so, since a repo still carrying one has every gate
# silently unenforced.
_MOVED_GUARDRAIL_FILE = ".otari-guardrails.yml"


def _hook_not_enforcing(message: str) -> None:
    """stderr alone reaches only debug logs, so `systemMessage` on stdout and a stderr line are both
    used; neither reaches the model.
    """
    click.echo(f"otari hook: {message}", err=True)
    click.echo(json.dumps({"systemMessage": f"otari hook: {message}"}))


def _failing_summary(failing: list[dict[str, Any]]) -> str:
    """`detail` is bounded at 500 characters since judge reasoning can run to 4,096; `.get()` keeps
    a missed field from raising outside fail-open protection.
    """
    return "\n".join(
        f"  [{'x' if gate.get('enforcement') == 'required' else '!'}] "
        f"{gate.get('gate_id', '?')}: {gate.get('message', '(no message)')}"
        + (f" ({str(gate['detail'])[:500]})" if gate.get("detail") else "")
        + (f" [{gate['source']}]" if gate.get("source") else "")
        for gate in failing
    )


def _guardrail_moved_notice(root: Path) -> str | None:
    if not (root / _MOVED_GUARDRAIL_FILE).is_file():
        return None
    return (
        f"{_MOVED_GUARDRAIL_FILE} is not read any more and no gate in it is being enforced. "
        f"Move it to {GUARDRAIL_FILE}, or split it into {GUARDRAIL_DIR}/."
    )


class GuardrailOrigin(Enum):
    REPO = (".otari/", "")
    USER = ("~/.otari/", "user:")

    def __init__(self, directory: str, gate_id_prefix: str) -> None:
        self.directory = directory
        self.gate_id_prefix = gate_id_prefix


class GuardrailFile(NamedTuple):
    path: Path
    origin: GuardrailOrigin


def _hook_discover_guardrail_files(root: Path) -> list[Path]:
    """`Path.glob` does not descend symlinked directories, so the scan cannot be walked out of the
    repo; verifiers live outside the scanned root.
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


def _hook_user_guardrail_files(root: Path | None) -> list[GuardrailFile]:
    try:
        home = Path.home()
        home_is_repo = root is not None and home.resolve() == root.resolve()
    except (OSError, RuntimeError):
        return []
    if home_is_repo:
        return []
    return [GuardrailFile(path, GuardrailOrigin.USER) for path in _hook_discover_guardrail_files(home)]


def _hook_guardrail_files_with_notice(
    root: Path | None, *, repo_only: bool = False
) -> tuple[list[GuardrailFile], str | None]:
    """Like `_hook_guardrail_files`, but falls back to `~/.otari/` when `root`'s `.otari` cannot be
    read, and supports `root is None` for user-level gates outside any repository.
    """
    if root is None:
        if repo_only:
            return [], None
        try:
            return _hook_user_guardrail_files(None), None
        except OSError as exc:
            return (
                [],
                f"could not read the guardrails of {GuardrailOrigin.USER.directory} ({exc}); "
                "no gate is being enforced.",
            )
    try:
        return _hook_guardrail_files(root, repo_only=repo_only), None
    except OSError as exc:
        if not repo_only:
            try:
                user_files = _hook_user_guardrail_files(root)
            except OSError:
                user_files = []
            if user_files:
                return (
                    user_files,
                    f"could not read the guardrails of {root} ({exc}); "
                    f"only the gates in {GuardrailOrigin.USER.directory} are being enforced.",
                )
        return [], f"could not read the guardrails of {root} ({exc}); no gate is being enforced."


def _hook_guardrail_files(root: Path, *, repo_only: bool = False) -> list[GuardrailFile]:
    """A repo file that links to one of the user's files is read once, as the user's, so the repo
    cannot turn it off.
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
    if file.origin is GuardrailOrigin.USER:
        home = Path.home()
        relative = _guardrails_relative_to(file.path, home) or _guardrails_relative_to(
            file.path.resolve(), home.resolve()
        )
        if relative is not None:
            return f"~/{relative}"
    return _guardrails_relative_to(file.path, root) or file.path.as_posix()


def _composed_guardrail_id(files: list[GuardrailFile], root: Path) -> str:
    """Each file keeps its own `policy.id` and a composed set has none, so this names it by where it
    came from.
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


class GuardrailReadError(Exception): ...


def _read_guardrail_files(files: list[GuardrailFile], root: Path) -> list[PolicyFile]:
    """`UnicodeDecodeError` does not name its file and `is_file()` does not guarantee the read
    succeeds, so the path goes in the message.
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
    if len(sources) == 1:
        return parse_policy_file(sources[0])
    return compose_policy(sources, policy_id=policy_id)


def _hook_guardrail_spec(root: Path, *, repo_only: bool = False) -> PolicySpec | None:
    files = _hook_guardrail_files(root, repo_only=repo_only)
    if not files:
        return None
    try:
        return _hook_load_guardrail(files, root).spec
    except (GuardrailReadError, PolicyError):
        fallback = _hook_load_one_origin(files, root)
        return None if fallback is None else fallback[1].spec


class _LoadedGuardrail(NamedTuple):
    name: str
    sources: list[PolicyFile]
    spec: PolicySpec
    origins: Mapping[str, GuardrailOrigin]


def _hook_load_guardrail(files: list[GuardrailFile], root: Path) -> _LoadedGuardrail:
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
    """The user's side loads first so a broken repo file cannot turn off the user's own gates."""
    for origin in (GuardrailOrigin.USER, GuardrailOrigin.REPO):
        subset = [file for file in files if file.origin is origin]
        if not subset or len(subset) == len(files):
            continue
        try:
            return origin, _hook_load_guardrail(subset, root)
        except (GuardrailReadError, PolicyError):
            continue
    return None


_GIT_LOCATION_VARS = frozenset({"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"})


def _git_env() -> dict[str, str]:
    """Inside a Git hook, exported `GIT_DIR`, `GIT_WORK_TREE` and `GIT_INDEX_FILE` override `cwd`,
    so they are dropped.
    """
    return {k: v for k, v in os.environ.items() if k not in _GIT_LOCATION_VARS}


def _hook_collect_changed_paths(repo_root: Path) -> list[str] | None:
    """Claude Code's Stop payload names no files, so Git status is the harness-agnostic ground
    truth, including changes a Bash call made.
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, explicit cwd
            ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            cwd=repo_root,
            env=_git_env(),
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
    # `-z` output is NUL-delimited and unquoted, so `weird -> name.txt` is not misread as a rename;
    # a rename or copy is two tokens, new path then old.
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
        if "R" in status:
            # A copy leaves its source unchanged; a rename does not.
            paths.append(tokens[index + 1])
        index += 2 if ("R" in status or "C" in status) else 1
    return paths


# Claude Code's denial wrapper is not a documented contract, so recognition is best-effort; both
# substrings since a PostToolUse failure already ran.
_PRETOOLUSE_DENIAL_MARKERS = ("PreToolUse:", "hook error:")


def _tool_result_text(content: object) -> str:
    """tool_result content may be a bare string or a list of blocks; Claude Code uses a bare string
    for a hook denial.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block["text"] for block in content if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return ""


def _hook_collect_transcript_commands(transcript_path: Path) -> list[str] | None:
    """Excluded from command evidence: sidechain records, PreToolUse-denied calls, and commands
    before the last edit-tool call, which never validated it.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    requested: list[tuple[str | None, str, int]] = []
    edit_positions: dict[str | None, int] = {}
    denied_ids: set[str] = set()
    position = 0
    decoder = json.JSONDecoder()
    for line in lines:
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


# No PreToolUse denial wrapper has been observed in Codex transcripts, so denied commands stay in
# evidence: a false "ran" beats a missed one.
_CODEX_COMMAND_TOOL_NAMES = frozenset({"Bash", "shell", "local_shell", "exec_command"})


def _applies_a_patch(command: str) -> bool:
    # Codex takes either spelling from a shell.
    return (_CODEX_PATCH_TOOL_NAME in command or "applypatch" in command) and "*** Begin Patch" in command


def _hook_collect_codex_transcript_commands(transcript_path: Path) -> list[str] | None:
    """Codex's rollout is JSONL `response_item` records; a Code Mode `exec` call's JS input is kept
    whole as the command. A command before the last patch never validated it, so it is excluded.
    """
    try:
        lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None

    commands: list[str] = []
    after_last_edit = 0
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
        if item_type in ("custom_tool_call", "function_call") and item.get("name") == _CODEX_PATCH_TOOL_NAME:
            after_last_edit = len(commands)
        elif item_type == "custom_tool_call" and item.get("name") == "exec":
            text = item.get("input")
            if isinstance(text, str) and text:
                if _applies_a_patch(text):
                    after_last_edit = len(commands)
                commands.append(text)
        elif item_type == "function_call" and item.get("name") in _CODEX_COMMAND_TOOL_NAMES:
            raw_arguments = item.get("arguments")
            # isinstance first: `arguments` might arrive pre-parsed, which would make json.loads
            # raise TypeError and crash the whole Stop invocation.
            if not isinstance(raw_arguments, str):
                continue
            try:
                arguments = json.loads(raw_arguments)
            except ValueError:
                continue
            if not isinstance(arguments, dict):
                continue
            for command in (arguments.get("command"), arguments.get("cmd")):
                if isinstance(command, list):
                    command = " ".join(str(part) for part in command)
                if isinstance(command, str) and command:
                    if _applies_a_patch(command):
                        after_last_edit = len(commands)
                    commands.append(command)
    return commands[after_last_edit:]


# JSONL transcripts tokenize densely (~1.7 chars/token), so these bounds keep the worst case under a
# 200K token limit.
_HOOK_JUDGE_MAX_DIFF_CHARS = 60_000
_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS = 40_000

_HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS = 10_000
_HOOK_JUDGE_MAX_OMITTED_NAMES = 20
# 120s was too tight: a trivial `claude -p` call measured over 2 minutes of overhead in one real
# run.
_HOOK_JUDGE_TIMEOUT_SECONDS = 300

_HOOK_JUDGE_DEFAULT_MAX_GATES = 5
_HOOK_JUDGE_MAX_GATES_CEILING = 20

# Bounds concurrent gate runs, not the per-run count, so one Stop event does not fork 20
# subprocesses at once.
_HOOK_GATE_MAX_WORKERS = 8

# Per-call caps do not bound the total, and Claude Code kills a hook at 600s and discards its
# output, so one shared deadline covers all judge gates.
_HOOK_JUDGE_TOTAL_BUDGET_SECONDS = 480

# Haiku, not the session's model; Codex has no stable small-model name, so its `--model` is omitted
# unless one is given.
_HOOK_JUDGE_DEFAULT_MODEL = "claude-haiku-4-5-20251001"

# pi's startup model is arbitrary, so gpt-oss-120b via the `otari` provider is named; without pi-
# otari it is missing and the gate degrades to error.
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
    """Only assistant `text` blocks are kept: tool payloads dominate size but carry no why-signal;
    sidechain and `thinking` blocks are excluded.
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
    """Codex assistant replies are `response_item` messages with role assistant and `output_text`
    content; `input_text` is the other direction.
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


def _hook_list_files(repo_root: Path, *flags: str) -> list[str] | None:
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, explicit cwd
            ["git", "ls-files", *flags, "--exclude-standard", "-z"],
            cwd=repo_root,
            env=_git_env(),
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
    """`--exclude-standard` keeps `.venv` and `node_modules` out; None is not [], which would send a
    judge an empty diff for a change of only new files.
    """
    return _hook_list_files(repo_root, "--others")


def _hook_repo_files(repo_root: Path) -> list[str] | None:
    """None means Git could not list them, so the caller skips the check rather than report on a
    guess.
    """
    return _hook_list_files(repo_root, "--cached", "--others")


def _hook_render_untracked_file(repo_root: Path, path: str) -> str:
    """A symlink is rendered as link text and never opened, since following it could read an outside
    file into a prompt; regular files use `O_NOFOLLOW`.
    """
    full = repo_root / path
    header = f"diff --git a/{path} b/{path}\nnew file\n"
    if full.is_symlink():
        try:
            return f"{header}Symlink to {os.readlink(full)}, target not read.\n"
        except OSError:
            return f"{header}Symlink, target not read.\n"
    try:
        # O_NOFOLLOW is POSIX-only; on Windows symlink creation is privileged and the is_symlink
        # check covers the unraced case.
        descriptor = os.open(full, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as handle:
            # Bounded so a huge untracked file is never read whole; 4 bytes per character is UTF-8's
            # maximum.
            raw = handle.read(_HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS * 4 + 1)
    except OSError:
        return f"{header}Unreadable, content not shown.\n"
    if b"\0" in raw:
        return f"{header}Binary file, content not shown.\n"
    content = raw.decode("utf-8", errors="replace")
    if len(content) > _HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS:
        content = content[:_HOOK_JUDGE_MAX_UNTRACKED_FILE_CHARS] + "\n... (file truncated)"
    lines = content.splitlines()
    body = "".join(f"+{line}\n" for line in lines)
    return f"{header}--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n{body}"


def _hook_collect_untracked_diff(repo_root: Path, budget: int) -> tuple[str, list[str]] | None:
    """Whole files only: a file that does not fit is left out rather than emitted as a fragment a
    judge would read as the end of the change, and its path is reported back.
    """
    paths = _hook_untracked_paths(repo_root)
    if paths is None:
        return None
    rendered: list[str] = []
    omitted: list[str] = []
    used = 0
    for path in paths:
        if used >= budget:
            omitted.append(path)
            continue
        hunk = _hook_render_untracked_file(repo_root, path)
        if used + len(hunk) > budget:
            omitted.append(path)
            continue
        rendered.append(hunk)
        used += len(hunk)
    return "".join(rendered), omitted


class _DiffRange(NamedTuple):
    base: str = "HEAD"
    head: str | None = None

    def git_diff_args(self) -> list[str]:
        return [self.base] if self.head is None else [self.base, self.head]


def _hook_collect_diff(repo_root: Path, diff_range: _DiffRange = _DiffRange()) -> str | None:
    """None is distinct from an empty diff and a failure never raises, since an exception would stop
    every other gate.
    """
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, explicit cwd
            ["git", "diff", *diff_range.git_diff_args()],
            cwd=repo_root,
            env=_git_env(),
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
    omitted: list[str] = []
    if diff_range.head is None:
        untracked = _hook_collect_untracked_diff(repo_root, _HOOK_JUDGE_MAX_DIFF_CHARS - len(diff))
        if untracked is None:
            return None
        found, omitted = untracked
        diff += found
    if len(diff) > _HOOK_JUDGE_MAX_DIFF_CHARS:
        click.echo(
            f"otari: diff is {len(diff):,} characters, over the {_HOOK_JUDGE_MAX_DIFF_CHARS:,} limit; "
            "judge gates will see only the first that many.",
            err=True,
        )
        diff = diff[:_HOOK_JUDGE_MAX_DIFF_CHARS] + "\n... (diff truncated)"
    if omitted:
        names = ", ".join(omitted[:_HOOK_JUDGE_MAX_OMITTED_NAMES])
        if len(omitted) > _HOOK_JUDGE_MAX_OMITTED_NAMES:
            names += f" and {len(omitted) - _HOOK_JUDGE_MAX_OMITTED_NAMES} more"
        click.echo(f"otari: new files left out of the diff judge gates see, over its limit: {names}.", err=True)
        diff += f"\n... (new files not shown: {names})"
    return diff


def _hook_build_judge_prompt(rubric: str, diff: str, transcript: str) -> str:
    return _HOOK_JUDGE_PROMPT_TEMPLATE.format(
        rubric=rubric,
        diff=diff or "(no diff collected)",
        transcript=transcript or "(no transcript collected)",
    )


_HOOK_JUDGE_CHARS_PER_TOKEN_ESTIMATE = 4


def _hook_estimate_tokens(text: str) -> int:
    return len(text) // _HOOK_JUDGE_CHARS_PER_TOKEN_ESTIMATE


def _hook_judge_log_path() -> Path:
    """Under the home directory, not the repo, so the audit trail survives `git clean` and is never
    committed.
    """
    return Path.home() / ".otari" / "judge-calls.log"


def _hook_judge_workdir() -> Path:
    """Runs from an isolated directory because running in the judged repo would trigger its own Stop
    hook recursively; `--bare` also breaks OAuth auth.
    """
    workdir = Path.home() / ".otari" / "judge-workdir"
    workdir.mkdir(parents=True, exist_ok=True)
    return workdir


# Guards the log write across concurrent worker threads; a single append being atomic is an OS
# coincidence that does not hold on Windows.
_HOOK_JUDGE_LOG_LOCK = threading.Lock()


def _hook_log_judge_call(repo_root: Path, gate_id: str, outcome: str, *, detail: str | None = None) -> None:
    """Best-effort: a write failure must never fail the hook; records counts and size only, never
    rubric, diff, transcript or output.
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


# Models often wrap the JSON verdict in a markdown fence despite the prompt (seen with `claude -p`),
# which must not count as a parse failure.
_HOOK_JUDGE_CODE_FENCE = re.compile(r"^```(?:json)?\s*\n(.*)\n```\s*$", re.DOTALL)


def _hook_strip_judge_code_fence(raw: str) -> str:
    stripped = raw.strip()
    fence_match = _HOOK_JUDGE_CODE_FENCE.match(stripped)
    return fence_match.group(1).strip() if fence_match else stripped


# `claude -p` reports "prompt is too long" on stdout with zero tokens billed; matched case-
# insensitively as a signal to retry smaller.
_HOOK_JUDGE_PROMPT_TOO_LONG_MARKER = "prompt is too long"

_HOOK_MAX_JUDGE_REASONING_LENGTH = 4_096


# Set in every model-CLI call so a hook the extension registers inside it (pi-otari, user-wide)
# exits at once rather than judging the judge.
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
    """`deadline` is shared across every gate and retry; past it this returns "error" without
    touching `subprocess`, else the timeout is capped to the rest.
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
        # OSError (mkdir, vanished binary) or ValueError (embedded NUL byte in an argv element) must
        # not propagate and skip every gate.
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
    """`--tools ""` and `--strict-mcp-config` stop an attacker-influenced diff from talking the
    model into tool or MCP use; too-long errors arrive on stdout.
    """
    argv = [claude_path, "--model", model, "--tools", "", "--strict-mcp-config", "--output-format", "json", "-p"]
    return _hook_run_judge_subprocess(
        argv, prompt, deadline=deadline, label="claude -p", unwrap=lambda stdout: _claude_p_answer(stdout, usage)
    )


def _hook_call_codex_exec(codex_path: str, model: str | None, prompt: str, *, deadline: float) -> tuple[str, str]:
    """`--sandbox read-only` bounds what an attempted tool call could do, since Codex cannot drop
    tool definitions. `codex exec` is already headless and rejects an approval flag.
    """
    argv = [codex_path, "exec", "-"]
    if model is not None:
        argv += ["--model", model]
    argv += [
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--ephemeral",
        "--color",
        "never",
    ]
    return _hook_run_judge_subprocess(argv, prompt, deadline=deadline, label="codex exec")


def _pi_print_argv(pi_path: str, model: str | None, *, judge: bool) -> list[str]:
    """`--mode json` because a reasoning model's thinking can land in plain-text output ahead of the
    answer (seen with gpt-oss-120b).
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
    """pi exits 0 even when the model call failed; the failure shows only as `stopReason: "error"`,
    returned as text so the caller reports it.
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
    """pi-otari must load so an Otari-routed model resolves, and it registers `otari hook` on Stop,
    so `_HOOK_NESTED_ENV` stops the nested hook.
    """
    return _hook_run_judge_subprocess(
        _pi_print_argv(pi_path, model, judge=True), prompt, deadline=deadline, label="pi -p", unwrap=_pi_final_text
    )


_JUDGE_CLI_BINARY_NAMES = {"claude": "claude", "codex": "codex", "pi": "pi"}

# pi prefers its own CLI so its configured model and Otari routing apply, then whichever of the
# other two is installed.
_JUDGE_CLI_DEFAULT_BY_HARNESS = {"claude-code": ("claude",), "codex": ("codex",), "pi": ("pi", "claude", "codex")}


def _hook_resolve_judge_cli(candidates: tuple[str, ...]) -> tuple[str, str] | None:
    for name in candidates:
        binary = shutil.which(_JUDGE_CLI_BINARY_NAMES[name])
        if binary:
            return name, binary
    return None


def _judge_dry_run_from_env() -> tuple[bool, str | None]:
    """Read here, not by Click, which exits 2 on a bad value and harnesses read that as block."""
    raw = os.environ.get("OTARI_HOOK_JUDGE_DRY_RUN")
    if not raw:
        return False, None
    try:
        return bool(click.BOOL.convert(raw, None, None)), None
    except click.BadParameter:
        return False, f"OTARI_HOOK_JUDGE_DRY_RUN={raw!r} is not true or false, so it is ignored"


def _parse_judge_cli(ctx: click.Context, param: click.Parameter, value: str | None) -> tuple[str, ...] | None:
    """None means no session-wide override: a gate's own `judge_cli` still wins, else the harness
    default applies.
    """
    if value is None:
        return None
    names, _ = _read_judge_cli(value)
    if names is None:
        raise click.BadParameter(
            f"must be a comma-separated list of: {', '.join(sorted(_JUDGE_CLI_BINARY_NAMES))} (got {value!r})."
        )
    return names


def _read_judge_cli(value: str | None) -> tuple[tuple[str, ...] | None, str | None]:
    """A value outside the backend names runs the harness default rather than failing, because both
    harnesses read the hook's usage error as a block.
    """
    if value is None:
        return None, None
    names = tuple(name.strip() for name in value.split(",") if name.strip())
    unsupported = [name for name in names if name not in _JUDGE_CLI_BINARY_NAMES]
    if not names or unsupported:
        return (
            None,
            f"ignored the judge CLI list {value!r} (not a list of: "
            f"{', '.join(sorted(_JUDGE_CLI_BINARY_NAMES))}); using the default for this harness.",
        )
    return names, None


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
    """A "prompt is too long" rejection retries once, only on `claude`, with the transcript dropped,
    since the diff is the primary evidence.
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
    started_ns: int
    ended_ns: int
    usage: tuple[ModelUsage, ...] = ()


def _usage_by_model(usages: list[ModelUsage]) -> tuple[ModelUsage, ...]:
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
    repo_root: Path
    changed_paths: list[str]
    diff_range: _DiffRange = _DiffRange()
    transcript_path: str | None = None


class _JudgeSettings(NamedTuple):
    """`max_gates` has no default so a caller cannot drop the configured cap by accident."""

    max_gates: int
    model: str | None = None
    dry_run: bool = False
    harness: str = "claude-code"
    cli_override: tuple[str, ...] | None = None


def _hook_collect_judge_verdicts(
    spec: PolicySpec, change: _JudgedChange, settings: _JudgeSettings, runs: dict[str, _GateRun] | None = None
) -> list[JudgeVerdict]:
    """Skipping a `when_changed` gate locally only saves work, as the server resolves it
    not_applicable anyway; threads suit workers blocked in subprocess.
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

    # None (collection failed) stays distinct from "" (none exists): collapsing them sends a diff-
    # less prompt a model may still pass.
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
        transcript = transcript[-_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS:]

    deadline = time.monotonic() + _HOOK_JUDGE_TOTAL_BUDGET_SECONDS

    def run_one(gate: JudgeGate) -> JudgeVerdict:
        # Logged before the call so a hung or killed model-CLI invocation still shows in the audit
        # trail.
        _hook_log_judge_call(change.repo_root, gate.id, "invoking")
        started_ns = time.time_ns()
        usage: list[ModelUsage] = []
        if diff_collection_failed:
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


_HOOK_CHECK_TIMEOUT_SECONDS = 30

_HOOK_CHECK_MAX_GATES_PER_RUN = 20

_HOOK_CHECK_TOTAL_BUDGET_SECONDS = 60

_HOOK_MAX_CHECK_DETAIL_LENGTH = 4_096


class _VerifierScope(NamedTuple):
    base: Path
    boundary: Path
    base_label: str
    boundary_label: str
    origin: GuardrailOrigin


def _verifier_scope(repo_root: Path, origin: GuardrailOrigin) -> _VerifierScope:
    if origin is GuardrailOrigin.USER:
        home = Path.home()
        return _VerifierScope(home, home / USER_VERIFIER_DIR, "~/", f"~/{USER_VERIFIER_DIR}/", origin)
    return _VerifierScope(repo_root, repo_root, "", "the repo root", origin)


def _verifier_scopes(origins: Mapping[str, GuardrailOrigin], guardrail_root: Path) -> dict[str, _VerifierScope]:
    return {gate_id: _verifier_scope(guardrail_root, origin) for gate_id, origin in origins.items()}


# NOTE: Without POSIX file ownership (Windows), a user-level verifier's target must stay inside its boundary.
_HAS_FILE_OWNERS = hasattr(os, "getuid")


class _VerifierRefusedError(Exception): ...


def _outside_boundary(scope: _VerifierScope, verifier: str) -> _VerifierRefusedError:
    return _VerifierRefusedError(f"verifier {verifier!r} resolves outside {scope.boundary_label}")


def _resolve_verifier(scope: _VerifierScope, verifier: str) -> Path:
    """A repo gate's script must resolve inside the repo since a clone is less trusted than its
    user; a user gate's target must be user-owned and private.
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
    """Exit 0 is pass, 1 is fail, else error; the verifier leads its own process group so a timeout
    also reaches backgrounded children holding the pipes.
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
        # A non-executable script, one without a shebang, or one removed after the is_file() check
        # raises OSError.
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
    """SIGKILL the group, not SIGTERM, since a verifier past its deadline already had its chance;
    falls back to the verifier alone without process groups.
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
    """Verifiers run concurrently against one working tree, so one that writes a fixed temp path or
    mutates the tree (`git stash`) can race.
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

    deadline = time.monotonic() + _HOOK_CHECK_TOTAL_BUDGET_SECONDS

    def run_one(gate: VerifierGate) -> CheckVerdict:
        started_ns = time.time_ns()
        outcome, detail = _hook_run_check_verifier(repo_root, gate.verifier, scope=scopes[gate.id], deadline=deadline)
        if runs is not None:
            runs[gate.id] = _GateRun(started_ns, time.time_ns())
        return CheckVerdict(gate_id=gate.id, outcome=cast(_VerdictOutcome, outcome), detail=detail)

    with ThreadPoolExecutor(max_workers=min(len(check_gates), _HOOK_GATE_MAX_WORKERS)) as executor:
        return list(executor.map(run_one, check_gates))


_process_loaded_ns: int | None = None


def time_checks_from(loaded_ns: int) -> None:
    global _process_loaded_ns  # noqa: PLW0603 - set once, by the console script, before any command runs
    _process_loaded_ns = loaded_ns


def _stdin_is_a_terminal() -> bool:
    """A named function so tests can choose: `CliRunner` swaps `sys.stdin`, so patching the stream
    never reaches the check.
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
    """Never raises: a report that cannot be made must not change the verdict."""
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
    """A value outside the cap's range runs the default rather than failing, because both harnesses
    read the hook's usage error as a block.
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
# Accepted and ignored: an older `otari hook setup` registered `--api-key`, and Click exits 2 on an
# unknown option, which harnesses read as block.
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
# A string, not the strict parser: Click exits 2 on a bad value, which harnesses read as block.
@click.option(
    "--judge-cli",
    envvar="OTARI_HOOK_JUDGE_CLI",
    default=None,
    help=(
        "Comma-separated, ordered judge-gate CLI backend(s) to try (claude, codex, pi); the first one "
        "found on PATH is used. A gate's own judge_cli overrides this; with neither set, defaults to "
        "whichever CLI --harness itself implies. Any other value runs the default, with a notice."
    ),
)
@click.option(
    "--judge-dry-run",
    is_flag=True,
    default=False,
    help=(
        "Run every applicable judge gate's own logic (policy parse, when_changed filtering, "
        "diff/transcript collection) but skip the real `claude -p` call, logging what would have "
        "run instead. For measuring how often a judge gate would fire before spending real model calls."
    ),
)
# A string, not a range: Click exits 2 on a bad value, which harnesses read as block.
@click.option(
    "--max-judges",
    envvar="OTARI_HOOK_MAX_JUDGES",
    default=None,
    help=(
        f"{_MAX_JUDGES_HELP} Defaults to {_HOOK_JUDGE_DEFAULT_MAX_GATES}, at most "
        f"{_HOOK_JUDGE_MAX_GATES_CEILING}. Any other value runs the default, with a notice."
    ),
)
# Registered by `otari receipts on`: reports repository and branch and reads no guardrail, so it
# never starts enforcing one.
@click.option("--task-only", is_flag=True, default=False, hidden=True)
@click.pass_context
def hook(
    ctx: click.Context,
    harness: str,
    repo_only: bool,
    task_only: bool,
    judge_model: str | None,
    judge_cli: str | None,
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
    not a required gate failing: a missing or malformed guardrail exits 0 and
    tells you on screen; the agent is not told.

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

    # At a terminal `json.load` would block on empty stdin with no prompt, which is what a person
    # exploring `otari hook` hits first.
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
    session_root = _hook_find_repo_root(repo)
    # The task and its budget stay with the session's repository; only the gates follow the target.
    if session_root is not None:
        report_task(payload, harness, session_root, os.environ)
    if task_only:
        # Only this entry tells the agent its task's budget, so a repository with a guardrail does not say it twice.
        answer = hook_answer(payload, session_root, os.environ) if session_root is not None else None
        if answer is not None:
            click.echo(json.dumps(answer))
        return
    if event == "PreToolUse":
        tool_name = payload.get("tool_name", "")
        tool_input = payload.get("tool_input") or {}
        if not isinstance(tool_input, dict):
            return
        command_fields = _HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS.get(harness, _HOOK_COMMAND_TOOL_FIELDS)
        is_apply_patch = harness == "codex" and tool_name == _CODEX_PATCH_TOOL_NAME
        edit_fields = _PI_EDIT_TOOL_PATH_FIELDS if harness == "pi" else _HOOK_EDIT_TOOL_PATH_FIELDS
        read_fields = _PI_READ_TOOL_PATH_FIELDS if harness == "pi" else _HOOK_READ_TOOL_PATH_FIELDS
        path_field = None if is_apply_patch else edit_fields.get(tool_name)
        read_field = read_fields.get(tool_name)
        command_field = command_fields.get(tool_name)
        if is_apply_patch or path_field or read_field:
            if is_apply_patch:
                patch_text = tool_input.get("command")
                if not patch_text:
                    return
                raw_targets = _hook_extract_patch_paths(patch_text)
                path_source: RunsAt = "pre_tool_use.edit_target"
            elif path_field:
                target = _hook_pi_normalize_path(tool_input.get(path_field), harness)
                if not target:
                    return
                raw_targets = [target]
                path_source = "pre_tool_use.edit_target"
            else:
                assert read_field is not None
                target = _hook_pi_normalize_path(tool_input.get(read_field), harness)
                if not target:
                    return
                raw_targets = [target]
                path_source = "pre_tool_use.read_target"

            targets_by_root: dict[Path | None, list[str]] = {}
            for raw_target in raw_targets:
                holding_roots = _hook_target_repo_roots(raw_target, repo)
                if holding_roots:
                    for holding_root in holding_roots:
                        ev = _hook_evidence_paths(raw_target, repo, holding_root)
                        if ev:
                            targets_by_root.setdefault(holding_root, []).extend(ev)
                else:
                    ev = _hook_unrooted_evidence_paths(raw_target, repo)
                    if ev:
                        targets_by_root.setdefault(None, []).extend(ev)
            if not targets_by_root:
                return

            all_failing: list[dict[str, Any]] = []
            all_notices: list[str] = []
            any_blocked = False
            for target_root, raw_paths in targets_by_root.items():
                paths = list(dict.fromkeys(raw_paths))
                effective_repo_only = repo_only and (
                    target_root is not None and session_root is not None and target_root == session_root
                )
                guardrail_files, discover_notice = _hook_guardrail_files_with_notice(
                    target_root, repo_only=effective_repo_only
                )
                if discover_notice is not None:
                    all_notices.append(discover_notice)
                if not guardrail_files:
                    if discover_notice is None and target_root is not None:
                        moved = _guardrail_moved_notice(target_root)
                        if moved is not None:
                            all_notices.append(moved)
                    continue
                label_root = target_root if target_root is not None else Path.home()
                try:
                    guardrail = _hook_load_guardrail(guardrail_files, label_root)
                except (GuardrailReadError, PolicyError) as exc:
                    failed_name = _composed_guardrail_id(guardrail_files, label_root)
                    fallback = _hook_load_one_origin(guardrail_files, label_root)
                    if fallback is None:
                        all_notices.append(f"could not load {failed_name} ({exc}); no gate is being enforced.")
                        continue
                    loaded_origin, guardrail = fallback
                    all_notices.append(
                        f"could not load {failed_name} ({exc}); "
                        f"only the gates in {loaded_origin.directory} are being enforced."
                    )
                evaluating_ns = time.time_ns()
                try:
                    check_result = check_policy(
                        guardrail.spec,
                        paths=paths,
                        commands=[],
                        path_source=path_source,
                        command_scope="call",
                        judge_results=None,
                        check_results=None,
                        max_command_length=None,
                    )
                except PolicyCheckError as exc:
                    all_notices.append(f"could not evaluate {guardrail.name} ({exc}); no gate is being enforced.")
                    continue
                _hook_report(
                    payload,
                    harness=harness,
                    moment=path_source,
                    guardrail=guardrail,
                    results=tuple(check_result.results),
                    started_ns=started_ns,
                    runs={},
                    evaluated_ns=time.time_ns(),
                    evidence=", ".join(paths) or None,
                )
                all_failing.extend(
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
                )
                if check_result.blocked:
                    any_blocked = True

            unique_notices = list(dict.fromkeys(all_notices))
            if not all_failing:
                if unique_notices:
                    _hook_not_enforcing("\n".join(unique_notices))
                return
            summary = _failing_summary(all_failing)
            if unique_notices:
                summary += f"\n  ({'; '.join(unique_notices)})"
            if any_blocked:
                click.echo(f"otari hook: blocked ({harness}, {event}):\n{summary}", err=True)
                raise SystemExit(2)
            message = f"otari hook: advisory warning(s) ({harness}, {event}):\n{summary}"
            click.echo(json.dumps({"systemMessage": message}))
            return
        if not command_field:
            return

    root = session_root
    if root is None:
        return

    guardrail_files, discover_notice = _hook_guardrail_files_with_notice(root, repo_only=repo_only)
    if not guardrail_files:
        if discover_notice is not None:
            _hook_not_enforcing(discover_notice)
            return
        moved = _guardrail_moved_notice(root)
        if moved is not None:
            _hook_not_enforcing(moved)
        return
    load_notice: str | None = discover_notice
    command_notices: list[str] = []
    try:
        guardrail = _hook_load_guardrail(guardrail_files, root)
    except (GuardrailReadError, PolicyError) as exc:
        # Fail-open: an unloadable guardrail must not exit nonzero and block the turn, but it is
        # said visibly since another person's file can cause it.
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

    paths = []
    # `[]` for the edit-tool branch means no command evidence for this call (not_applicable); only
    # Stop sets None, when it collected nothing.
    commands: list[str] | None = []
    command_scope: EvidenceScope = "call"
    path_source_cmd: RunsAt | None = None
    # None, not [], resolves judge gates not_applicable on PreToolUse, where no diff or transcript
    # exists; only Stop assigns a real list.
    judge_results: list[JudgeVerdict] | None = None
    # None, not [], resolves verifier gates not_applicable on PreToolUse for the same reason as
    # judge_results.
    check_results: list[CheckVerdict] | None = None
    runs: dict[str, _GateRun] = {}
    evidence_ns: int | None = None
    if event == "PreToolUse":
        tool_name = payload.get("tool_name", "")
        tool_input = payload.get("tool_input") or {}
        command_fields = _HOOK_COMMAND_TOOL_FIELDS_BY_HARNESS.get(harness, _HOOK_COMMAND_TOOL_FIELDS)
        command_field = command_fields.get(tool_name)
        if command_field:
            command = tool_input.get(command_field)
            if not isinstance(command, str) or not command:
                return
            # Pieces, not a truncated head: an oversize command fails the check open, and cutting
            # the tail lets a forbidden command after a long heredoc through.
            commands = _prepare_hook_commands([command], spec, report_notice=command_notices.append)
            path_source_cmd = "pre_tool_use.command"
        else:
            return
    elif event == "Stop":
        collected = _hook_collect_changed_paths(root)
        if collected is None:
            _hook_not_enforcing("could not read Git state; no gate is being enforced.")
            return
        paths = collected
        path_source_cmd = "stop.working_tree"

        # Absent or unreadable transcript submits None, not `[]`, so a required command gate
        # resolves unknown rather than reading a failed collection as a pass.
        transcript_path = payload.get("transcript_path")
        if harness == "pi":
            # pi's session file is not Claude-format, so it is not parsed; the extension sends the
            # session's commands as `bash_commands`.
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
            commands = _prepare_hook_commands(commands, spec, report_notice=command_notices.append)

        max_gates, cap_notice = _hook_judge_gate_cap(max_judges)
        if cap_notice is not None:
            load_notice = cap_notice if load_notice is None else f"{load_notice}; {cap_notice}"
        judge_backends, cli_notice = _read_judge_cli(judge_cli)
        if cli_notice is not None:
            load_notice = cli_notice if load_notice is None else f"{load_notice}; {cli_notice}"
        env_dry_run, dry_run_notice = _judge_dry_run_from_env()
        if dry_run_notice is not None:
            load_notice = dry_run_notice if load_notice is None else f"{load_notice}; {dry_run_notice}"
        evidence_ns = time.time_ns()
        judge_results = _hook_collect_judge_verdicts(
            spec,
            _JudgedChange(repo_root=root, changed_paths=paths, transcript_path=transcript_path),
            _JudgeSettings(
                model=judge_model,
                dry_run=judge_dry_run or env_dry_run,
                harness=harness,
                cli_override=judge_backends,
                max_gates=max_gates,
            ),
            runs,
        )
        check_results = _hook_collect_check_verdicts(spec, root, paths, _verifier_scopes(guardrail.origins, root), runs)
    else:
        return

    evaluating_ns = time.time_ns()
    try:
        check_result = check_policy(
            spec,
            paths=paths,
            commands=commands,
            path_source=path_source_cmd,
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
    evidence = None
    if event == "PreToolUse":
        evidence = "\n".join(commands or []) or ", ".join(dict.fromkeys(paths)) or None
    _hook_report(
        payload,
        harness=harness,
        moment="stop" if event == "Stop" else path_source_cmd or str(event),
        guardrail=guardrail,
        results=tuple(check_result.results),
        started_ns=started_ns,
        runs=runs,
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

    # `failing` mirrors Outcome's non-blocking set, not just pass, so a not_applicable is not
    # reported as needing attention.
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
        # Claude Code overrides a Stop hook that blocks eight times running, so keep blocking and
        # say plainly that the block is finite.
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
    # Exit 0 with stderr is invisible: Claude Code shows non-blocking stderr only in debug logs, so
    # `systemMessage` on stdout carries the warning.
    message = f"otari hook: advisory warning(s) ({harness}, {event}):\n{summary}"
    if command_notices:
        notice_text = "\n".join(f"otari hook: {notice}" for notice in command_notices)
        click.echo(notice_text, err=True)
        message = f"{notice_text}\n{message}"
    output: dict[str, Any] = {"systemMessage": message}
    # A judge gate cannot use exit 2, so only its `fail` goes to Stop's `additionalContext` for the
    # model; error, not_run and unknown claim no finding.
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
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return None
