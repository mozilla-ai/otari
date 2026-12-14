"""Unit tests for `otari hook`, the native hook-protocol transport.

Mocks the evaluation boundary (`check_policy`) and the Git boundary
(subprocess.run) so these run with no real repository: what is under test is
the payload the harness sends, the evidence collected from it and the answer
written back, not the evaluation itself, which is covered in
tests/unit/agent_gates/.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from click.testing import CliRunner

import otari_agent.hook as hook_cli
from otari_agent.domain.check import PolicyCheckError, PolicyCheckResult
from otari_agent.domain.evaluators import evaluate_command
from otari_agent.domain.policy import parse_policy
from otari_agent.domain.types import (
    CheckVerdict,
    CommandEvidence,
    CommandGate,
    Enforcement,
    GateResult,
    JudgeVerdict,
    Outcome,
    PolicySpec,
)

pytestmark = pytest.mark.usefixtures("isolated_home", "no_otari_env")


def _guardrail_path(root: Path) -> Path:
    """`.otari/guardrails.yml` under `root`, with its parent directory created."""
    path = root / hook_cli.GUARDRAIL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# One gate, and one that matches nothing, because `otari hook` now parses the
# guardrail before it does anything with it (composing a directory needs the
# gates, not just the bytes), so an empty `gates:` is a guardrail that does not
# parse rather than one with nothing to say.
_GATES_YAML = (
    "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n"
    "  - id: inert\n"
    "    type: path\n"
    "    runs: [pre_tool_use.edit_target, stop.working_tree]\n"
    "    enforcement: advisory\n"
    "    forbidden: ['no-path-is-ever-called-this']\n"
    "    message: m\n"
)


def _verdict(payload: dict[str, Any]) -> PolicyCheckResult:
    """A `check_policy` result built from the gate dicts a test declares."""
    return PolicyCheckResult(
        policy_id="test",
        schema_version="1.0",
        results=tuple(
            GateResult(
                gate_id=gate["gate_id"],
                enforcement=cast(Enforcement, gate["enforcement"]),
                outcome=Outcome(gate["outcome"]),
                message=gate.get("message", ""),
                detail=gate.get("detail"),
                source=gate.get("source"),
            )
            for gate in payload["results"]
        ),
        blocked=payload["blocked"],
    )


@pytest.fixture(autouse=True)
def _judge_log_in_tmp_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Redirect the judge-call audit log away from the real ~/.otari/, for every test in this module."""
    monkeypatch.setattr(hook_cli, "_hook_judge_log_path", lambda: tmp_path / "judge-calls.log")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / ".git").mkdir()
    _guardrail_path(tmp_path).write_text(_GATES_YAML, encoding="utf-8")
    return tmp_path


def _invoke(payload: dict[str, Any], **extra_args: str) -> Any:
    args: list[str] = []
    for key, value in extra_args.items():
        args += [f"--{key.replace('_', '-')}", value]
    return CliRunner().invoke(hook_cli.hook, args, input=json.dumps(payload))


def _system_message(result: Any) -> str:
    """The `systemMessage` on stdout: what Claude Code shows for a hook that exits 0, unlike stderr."""
    return str(json.loads(result.stdout)["systemMessage"])


def test_pretooluse_blocks_a_forbidden_edit(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    monkeypatch.setattr(
        hook_cli,
        "check_policy",
        lambda *a, **k: _verdict(
            {
                "blocked": True,
                "results": [{"gate_id": "g", "enforcement": "required", "outcome": "fail", "message": "no"}],
            }
        ),
    )
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "CHANGELOG.md")},
    }
    result = _invoke(payload)
    assert result.exit_code == 2, result.output
    assert "no" in result.output


def test_pretooluse_allows_when_not_blocked(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    monkeypatch.setattr(hook_cli, "check_policy", lambda *a, **k: _verdict({"blocked": False, "results": []}))
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "README.md")},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output


def test_pretooluse_ignores_unhandled_tools(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    called = False

    def fake_check(*args: object, **kwargs: Any) -> PolicyCheckResult:
        nonlocal called
        called = True
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        # Grep, not Read: Read is collected as `pre_tool_use.read_target`
        # evidence now, and Grep is deliberately still not, since it returns
        # matching lines rather than whole contents.
        "tool_name": "Grep",
        "tool_input": {"pattern": "SECRET", "path": str(repo / "README.md")},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert not called, "a tool call this integration does not name must never reach the Hook Server"


@pytest.mark.parametrize("tool_name", ["Grep", "Glob"])
def test_pretooluse_does_not_gate_the_narrow_search_tools(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tool_name: str
) -> None:
    """Grep and Glob stay ungated even though both name a path.

    They return matching lines and file names rather than whole contents, and
    reading one line through a narrow pattern is the mitigation a secret gate's
    own message should recommend. Gating them would refuse the workaround.
    """
    called = False

    def fake_check(*args: object, **kwargs: Any) -> PolicyCheckResult:
        nonlocal called
        called = True
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": tool_name,
        "tool_input": {"path": str(repo / ".env"), "pattern": "*"},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert not called


def test_pretooluse_submits_a_read_target_as_its_own_moment(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """A Read call submits its target labeled `pre_tool_use.read_target`.

    The label is the whole point: it is what lets a gate that asked about
    reads see this, and what keeps it away from every path gate written before
    reads were collectable at all.
    """
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [
                    {"gate_id": "no-secret-reads", "enforcement": "required", "outcome": "fail", "message": "no"}
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Read",
        "tool_input": {"file_path": str(repo / ".env")},
    }
    result = _invoke(payload)
    assert result.exit_code == 2, result.output
    assert captured["paths"] == [".env"]
    assert captured["path_source"] == "pre_tool_use.read_target"
    assert captured["commands"] == []


def test_a_read_outside_the_repo_submits_nothing(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """Mirrors the edit branch: a path no repo-relative glob can name is not evidence."""
    called = False

    def fake_check(*args: object, **kwargs: Any) -> PolicyCheckResult:
        nonlocal called
        called = True
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    # The `repo` fixture is tmp_path itself, so "outside" has to climb above
    # it rather than sit beside anything in it.
    outside = repo.parent / "elsewhere.env"
    outside.write_text("SECRET=1\n", encoding="utf-8")
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Read",
        "tool_input": {"file_path": str(outside)},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert not called


def test_pretooluse_submits_a_bash_command_for_command(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [
                    {"gate_id": "no-force-push", "enforcement": "required", "outcome": "fail", "message": "no"}
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": "git push --force"},
    }
    result = _invoke(payload)
    assert result.exit_code == 2, result.output
    assert captured["commands"] == ["git push --force"]
    assert captured["paths"] == []


def test_an_oversize_bash_command_is_split_rather_than_rejected(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """The evaluator rejects a command over its limit, and that rejection fails
    the whole check open. A Bash call carrying a long argument clears the limit
    routinely, so the command is submitted in pieces that fit, not dropped and
    not reduced to its head.
    """
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    command = "npm install " + "x" * 8000
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    sent = captured["commands"]
    assert sent
    assert all(len(piece) <= hook_cli._HOOK_MAX_COMMAND_LENGTH for piece in sent)
    assert "npm install" in sent
    assert "checking only the first" not in result.output


_FORCE_PUSH_GATE = (
    'schema_version: "1.0"\npolicy:\n  id: test\ngates:\n'
    "  - id: no-force-push\n"
    "    type: command\n"
    "    runs: [pre_tool_use.command]\n"
    "    enforcement: required\n"
    '    forbidden: ["git push --force"]\n'
    "    message: Force-pushing rewrites shared history.\n"
)


def _heredoc_then(tail: str, *, filler: str = "a", count: int = 4200) -> str:
    """A heredoc longer than the per-command cap, then `tail` on the following lines."""
    return f"cat <<'EOF'\n{filler * count}\nEOF\n{tail}"


def test_pretooluse_blocks_a_forbidden_command(repo: Path) -> None:
    """The short command from the issue's table still blocks."""
    _guardrail_path(repo).write_text(_FORCE_PUSH_GATE, encoding="utf-8")
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": "git push --force"},
    }
    result = _invoke(payload, harness="claude-code")
    assert result.exit_code == 2, result.output
    assert "no-force-push" in result.output


def test_pretooluse_blocks_a_forbidden_command_after_a_long_heredoc(repo: Path) -> None:
    """A required command gate sees past a heredoc that used to hide the tail.

    The command is longer than 4,096 characters, and `git push --force` is on
    the line after the heredoc. Checking only the head used to exit 0.
    """
    _guardrail_path(repo).write_text(_FORCE_PUSH_GATE, encoding="utf-8")
    command = _heredoc_then("git push --force", filler="body\n", count=10_000)
    assert len(command) > hook_cli._HOOK_MAX_COMMAND_LENGTH
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }
    result = _invoke(payload, harness="claude-code")
    assert result.exit_code == 2, result.output
    assert "no-force-push" in result.output
    assert "checking only the first" not in result.output


def test_pretooluse_allows_an_ordinary_command(repo: Path) -> None:
    _guardrail_path(repo).write_text(_FORCE_PUSH_GATE, encoding="utf-8")
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": "git status"},
    }
    result = _invoke(payload, harness="claude-code")
    assert result.exit_code == 0, result.output
    assert "no-force-push" not in result.output


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(_heredoc_then("git status"), id="heredoc-then-status"),
        pytest.param(_heredoc_then("echo ok\ngit status"), id="multiline-after-heredoc"),
        pytest.param(_heredoc_then("echo ok", filler="é"), id="unicode-heredoc"),
        pytest.param("echo " + "a" * 5000 + "; git push --force-with-lease", id="long-line-safer-flag"),
        pytest.param('echo "' + "a" * 5000 + ' git push --force"; echo ok', id="phrase-inside-quotes"),
        pytest.param("echo café && git status", id="unicode-ordinary"),
    ],
)
def test_pretooluse_allows_commands_that_do_not_run_the_forbidden_phrase(repo: Path, command: str) -> None:
    """Long and ordinary commands that do not run the forbidden phrase still pass."""
    _guardrail_path(repo).write_text(_FORCE_PUSH_GATE, encoding="utf-8")
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }
    result = _invoke(payload, harness="claude-code")
    assert result.exit_code == 0, result.output


def test_a_forbidden_phrase_inside_a_long_heredoc_body_is_not_a_command(repo: Path) -> None:
    _guardrail_path(repo).write_text(_FORCE_PUSH_GATE, encoding="utf-8")
    command = f"cat <<'EOF'\n{'a' * 4200}\ngit push --force\nEOF\necho ok"
    assert len(command) > hook_cli._HOOK_MAX_COMMAND_LENGTH
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }
    result = _invoke(payload, harness="claude-code")
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "command",
    [
        pytest.param("echo " + "a" * 5000 + "; git push --force", id="long-line"),
        pytest.param(("echo step\n" * 500) + "git push --force", id="many-lines"),
        pytest.param(_heredoc_then("git push --force", filler="é"), id="unicode-heredoc"),
        pytest.param(_heredoc_then("git -C repo push --force"), id="git-global-option"),
        pytest.param("git -c alias.unused=" + "x" * 5000 + " push --force", id="oversize-git-global-option"),
        pytest.param("word " * 900 + "git push --force", id="phrase-past-the-old-cut"),
        pytest.param("word " * 817 + "git push --force", id="phrase-straddles-first-window"),
        pytest.param("echo " + "x" * 5000 + " git push --force", id="phrase-after-oversize-argument"),
        pytest.param("/" + "a/" * 2040 + "git push --force", id="executable-path-fits-alone"),
        pytest.param("/" + "a/" * 2100 + "git push --force", id="oversize-executable-path"),
    ],
)
def test_pretooluse_blocks_a_forbidden_command_past_the_length_cap(repo: Path, command: str) -> None:
    _guardrail_path(repo).write_text(_FORCE_PUSH_GATE, encoding="utf-8")
    assert len(command) > hook_cli._HOOK_MAX_COMMAND_LENGTH
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": command},
    }
    result = _invoke(payload, harness="claude-code")
    assert result.exit_code == 2, result.output
    assert "no-force-push" in result.output


@pytest.mark.parametrize(
    ("command", "phrase"),
    [
        pytest.param("./scripts/deploy.sh " + "x" * 5000, "**/deploy.sh", id="basename"),
        pytest.param("./scripts/deploy.sh --force " + "x" * 5000, "**/deploy.sh --force", id="tail-token"),
        pytest.param('"./my scripts/deploy.sh" ' + "x" * 5000, "**/my*/deploy.sh", id="quoted-head"),
    ],
)
def test_a_path_glob_phrase_still_matches_an_oversize_command_in_command_position(command: str, phrase: str) -> None:
    """A long command keeps its head path, so a glob phrase in command position still matches."""
    spec = parse_policy(_FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps([phrase])), source="test.yml")
    assert len(command) > hook_cli._HOOK_MAX_COMMAND_LENGTH

    prepared = hook_cli._prepare_hook_commands([command], spec)

    assert prepared is not None
    gate = spec.gates[0]
    assert isinstance(gate, CommandGate)
    result = evaluate_command(gate, CommandEvidence(commands=tuple(prepared)))
    assert result.outcome is Outcome.FAIL


@pytest.mark.parametrize(
    ("phrase", "command", "expected"),
    [
        pytest.param(
            "**/deploy.sh",
            "/usr/bin/printf " + " ".join(["x" * 100] * 45),
            Outcome.PASS,
            id="head-only",
        ),
        pytest.param(
            "**/deploy.sh --force",
            "./scripts/deploy.sh --force " + " ".join(["x" * 100] * 45),
            Outcome.FAIL,
            id="head-and-one-token",
        ),
    ],
)
def test_a_path_glob_phrase_needs_only_the_head_and_the_tokens_it_matches(
    phrase: str, command: str, expected: Outcome
) -> None:
    """A long argument list stays representable: the head keeps the tokens a phrase needs, not all of them."""
    spec = parse_policy(_FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps([phrase])), source="test.yml")
    assert len(command) > hook_cli._HOOK_MAX_COMMAND_LENGTH

    prepared = hook_cli._prepare_hook_commands([command], spec)

    assert prepared is not None
    gate = spec.gates[0]
    assert isinstance(gate, CommandGate)
    assert evaluate_command(gate, CommandEvidence(commands=tuple(prepared))).outcome is expected


def test_an_ordinary_phrase_does_not_size_the_head_piece_of_a_glob_headed_one() -> None:
    """The head piece carries only what a glob-headed phrase needs, not the longest phrase's tokens.

    An ordinary two-token phrase set the overlap the head piece kept, so the
    head took an argument the glob-headed phrase never needed; that piece then
    passed the per-command cap on its own, preparation returned None and the
    gate went unknown on a command nothing forbids.
    """
    spec = parse_policy(
        _FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps(["**/deploy.sh", "git push --force"])),
        source="test.yml",
    )
    command = "/usr/bin/printf " + "x" * 4085
    assert len(command) > hook_cli._HOOK_MAX_COMMAND_LENGTH

    prepared = hook_cli._prepare_hook_commands([command], spec)

    assert prepared is not None
    gate = spec.gates[0]
    assert isinstance(gate, CommandGate)
    assert evaluate_command(gate, CommandEvidence(commands=tuple(prepared))).outcome is Outcome.PASS


def test_a_glob_headed_run_that_will_not_fit_beside_its_head_submits_no_evidence(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A head emitted without the tokens following it is not the evidence a path-glob phrase needs.

    The basename-headed pieces cannot match a path-glob phrase in command position,
    so a forbidden gate would pass and a required one would fail on a command that
    does match.
    """
    phrase = "**/deploy.sh **"
    spec = parse_policy(_FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps([phrase])), source="test.yml")
    command = "./scripts/deploy.sh " + "x" * 4077
    assert len(command) > hook_cli._HOOK_MAX_COMMAND_LENGTH

    assert hook_cli._prepare_hook_commands([command], spec) is None
    assert "executable path head" in capsys.readouterr().err


def test_a_head_beside_an_argument_no_phrase_matches_still_submits_evidence() -> None:
    """A head that cannot keep a token beside it costs no more than dropping that piece.

    The head plus the 4,080-character argument passes the cap, but
    `**/deploy.sh --force` cannot match an argument that long: the basename-only
    pieces cover the run, so preparation drops the head piece and submits the
    rest rather than reporting None and resolving the gate unknown on a command
    nothing forbids. The `**/deploy.sh **` case above is what still refuses,
    because a phrase does match the window there.
    """
    spec = parse_policy(
        _FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps(["**/deploy.sh --force"])), source="test.yml"
    )
    command = "./scripts/deploy.sh " + "a" * 4080 + " tail" * 3 + " " + "b" * 4000
    assert len(command) > hook_cli._HOOK_MAX_COMMAND_LENGTH

    prepared = hook_cli._prepare_hook_commands([command], spec)

    assert prepared is not None
    assert not any(piece.startswith("./scripts/deploy.sh") for piece in prepared)
    gate = spec.gates[0]
    assert isinstance(gate, CommandGate)
    assert evaluate_command(gate, CommandEvidence(commands=tuple(prepared))).outcome is Outcome.PASS


def test_an_original_head_that_does_not_fit_submits_no_evidence(capsys: pytest.CaptureFixture[str]) -> None:
    """A head that quotes past the cap is unrepresentable rather than silently dropped."""
    spec = parse_policy(_FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps(["**/.env"])), source="test.yml")
    head = "./" + "/".join(["a'" * 100] * 7) + "/.env"
    quoted_head = shlex.quote(head)
    assert len(quoted_head) > hook_cli._HOOK_MAX_COMMAND_LENGTH

    assert hook_cli._prepare_hook_commands([quoted_head + " " + "x" * 200], spec) is None
    assert "executable path head" in capsys.readouterr().err


def test_an_oversized_argument_a_path_glob_could_match_submits_no_evidence(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A path glob matches an argument, so an argument the cap cannot hold is not silently dropped.

    The literal-only skip is safe because the whole phrase has to fit in one piece,
    so no phrase token can ever equal a command token longer than the cap. A path
    glob is short enough to sit in the policy while matching a path of any length,
    and dropping this argument would leave `**/.env` unmatched: the starter gate
    would pass on a command that reads the file.
    """
    spec = parse_policy(_FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps(["**/.env"])), source="test.yml")
    path = "./" + "/".join(["a'" * 100] * 7) + "/.env"
    quoted = shlex.quote(path)
    assert len(path) < hook_cli._HOOK_MAX_COMMAND_LENGTH < len(quoted)

    assert hook_cli._prepare_hook_commands(["cat " + quoted], spec) is None
    assert "a path glob could match" in capsys.readouterr().err


def _echo_env_command(b_length: int) -> str:
    """`echo` plus one argument that carries a `**/.env` match near its end."""
    path = "./" + "/".join(["a" * 200] * 20) + "/" + "b" * b_length + "/.env"
    return "echo " + path


def _echo_env_spec() -> PolicySpec:
    return parse_policy(
        _FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps(["echo **/.env"])), source="test.yml"
    )


def test_a_glob_match_lost_between_pieces_submits_no_evidence(capsys: pytest.CaptureFixture[str]) -> None:
    """A run split across pieces must keep a glob match whole, or submit nothing.

    At 65 `b`s the command is one character over the cap, so each token fits on
    its own and the oversized-argument scan never runs. The split puts `echo`
    and the path in different pieces, and neither piece matches `echo **/.env`
    on its own, so the forbidden gate would pass on a command that names the
    file. A required gate must resolve unknown instead.
    """
    command = _echo_env_command(65)
    assert len(command) == hook_cli._HOOK_MAX_COMMAND_LENGTH + 1

    assert hook_cli._prepare_hook_commands([command], _echo_env_spec()) is None
    assert "cannot fit in one command piece" in capsys.readouterr().err


def test_a_glob_window_is_covered_by_an_earlier_piece_that_ends_later(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """A later piece can end earlier than the one before it, and the window is still covered.

    At a two-token overlap this run's pieces are (0, 3), (1, 2), (2, 3) and
    (3, 4): the second one takes the head prefix and ends at 2, before the first
    ends. `b **/.env` starts at token 1, so its window [1, 3) is the first piece's
    work, and a coverage check that read only the last piece starting at or
    before the window missed it. The run then read as unrepresentable and the
    required gate went unknown instead of passing.
    """
    require = json.dumps(["b **/.env", "git push --force"])
    _guardrail_path(repo).write_text(
        'schema_version: "1.0"\npolicy:\n  id: test\ngates:\n'
        "  - id: require-env-read\n"
        "    type: command_if_changed\n"
        "    runs: [stop.session]\n"
        "    enforcement: required\n"
        "    when_changed: [README.md]\n"
        f"    require: {require}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(hook_cli, "_hook_collect_changed_paths", lambda root: ["README.md"])
    command = "a b ./" + "a/" * 2043 + ".env tail"
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(_transcript_line(command=command) + "\n", encoding="utf-8")
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}

    result = _invoke(payload, harness="claude-code")

    assert result.exit_code == 0, result.output


def test_a_glob_match_that_fits_in_one_piece_still_fails() -> None:
    """At 64 `b`s the whole command fits, so the same match is still submitted intact."""
    command = _echo_env_command(64)
    assert len(command) == hook_cli._HOOK_MAX_COMMAND_LENGTH
    spec = _echo_env_spec()

    prepared = hook_cli._prepare_hook_commands([command], spec)

    assert prepared == [command]
    gate = spec.gates[0]
    assert isinstance(gate, CommandGate)
    assert evaluate_command(gate, CommandEvidence(commands=tuple(prepared))).outcome is Outcome.FAIL


def test_a_short_glob_matching_run_survives_a_split_with_evidence() -> None:
    """A window that fits in one piece is kept, even when later tokens split the command."""
    command = "echo ./.env " + " ".join(["x" * 200] * 30)
    assert len(command) > hook_cli._HOOK_MAX_COMMAND_LENGTH
    spec = _echo_env_spec()

    prepared = hook_cli._prepare_hook_commands([command], spec)

    assert prepared is not None
    assert any(piece.startswith("echo ./.env") for piece in prepared)
    gate = spec.gates[0]
    assert isinstance(gate, CommandGate)
    assert evaluate_command(gate, CommandEvidence(commands=tuple(prepared))).outcome is Outcome.FAIL


def test_the_glob_window_coverage_check_costs_one_bisect_per_window() -> None:
    """Covering a long run's windows stays linear in the windows, not in windows times pieces.

    The pieces of a run start and end left to right, so the last one starting at
    or before a window reaches furthest and the coverage check is a bisect. The
    scan runs over the whole run before any piece is yielded, so the aggregate
    limits that bound piece generation do not cut it short: at a few hundred
    thousand windows and a few hundred pieces, comparing each window against
    every piece held a hook call for seconds here.
    """
    spec = parse_policy(_FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps(["**/.env"])), source="test.yml")
    command = "cat " + " ".join(["a"] * 999_000)
    assert len(command) < hook_cli._HOOK_MAX_TOTAL_COMMAND_CHARS

    start = time.monotonic()
    prepared = hook_cli._prepare_hook_commands([command], spec)
    elapsed = time.monotonic() - start

    assert prepared is not None
    assert elapsed < 5


def test_a_glob_aware_run_bounds_the_ranges_it_builds(capsys: pytest.CaptureFixture[str]) -> None:
    """A glob policy that reads a whole run stops building its ranges at the aggregate limit.

    The coverage check needs every range of a run, which is the work the limits
    that bound pieces never see: at a 2,046-token overlap this command yields
    about 498,000 ranges, and building them all held the hook call long before
    a limit could stop the pieces. Past the limit the run submits no evidence,
    so a required gate goes unknown rather than the check running that long.
    """
    phrase = " ".join(["a"] * 2047)
    spec = parse_policy(
        _FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps(["**/.env", phrase])), source="test.yml"
    )

    start = time.monotonic()
    prepared = hook_cli._prepare_hook_commands(["a " * 500_000], spec)
    elapsed = time.monotonic() - start

    assert prepared is None
    assert elapsed < 3
    assert "single command run yields more" in capsys.readouterr().err


def test_the_oversized_argument_path_glob_scan_is_bounded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A large glob policy against many oversized arguments cannot scan unbounded.

    The glob comparison runs before any piece is yielded, so the limits that
    bound piece generation do not account for it: ten thousand `**/gNNNN`
    phrases against five hundred oversized arguments is five million
    comparisons. Past the budget the run submits no evidence at all, so a
    required gate goes unknown rather than the scan running that long.
    """
    phrases = [f"**/g{index:04d}" for index in range(10)]
    spec = parse_policy(_FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps(phrases)), source="test.yml")
    command = "./run.sh " + " ".join(["y" * 4200] * 50)
    monkeypatch.setattr(hook_cli, "_HOOK_MAX_PATH_GLOB_COMPARISONS", 25)
    comparisons = 0
    # `getattr`: hook.py imports the matcher rather than defining it, and a
    # monkeypatched name is read back here only to count what reached it.
    real_any_path_matches: Callable[[tuple[str, ...], tuple[str, ...]], bool] = getattr(hook_cli, "any_path_matches")

    def counted_any_path_matches(patterns: tuple[str, ...], paths: tuple[str, ...]) -> bool:
        nonlocal comparisons
        comparisons += len(patterns) * len(paths)
        return real_any_path_matches(patterns, paths)

    monkeypatch.setattr(hook_cli, "any_path_matches", counted_any_path_matches)

    start = time.monotonic()
    assert hook_cli._prepare_hook_commands([command], spec) is None
    elapsed = time.monotonic() - start

    assert comparisons <= 25
    assert "path-glob scan" in capsys.readouterr().err
    assert elapsed < 5


def test_pretooluse_does_not_pass_an_oversized_argument_a_path_glob_matches(repo: Path) -> None:
    """The starter `**/.env` gate resolves unresolved rather than passing on that command."""
    _guardrail_path(repo).write_text(
        _FORCE_PUSH_GATE.replace('["git push --force"]', json.dumps(["**/.env"])), encoding="utf-8"
    )
    path = "./" + "/".join(["a'" * 100] * 7) + "/.env"
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": "cat " + shlex.quote(path)},
    }

    result = _invoke(payload, harness="claude-code")

    assert result.exit_code == 2, result.output
    assert "a path glob could match" in result.output


def test_a_literal_only_policy_still_skips_an_oversized_argument() -> None:
    """No path glob can match it, so the literal-only skip keeps dropping an overlong argument."""
    spec = parse_policy(_FORCE_PUSH_GATE, source="test.yml")

    prepared = hook_cli._prepare_hook_commands(["echo " + "x" * 5000], spec)

    assert prepared == ["echo"]


def test_a_literal_only_policy_gains_no_pieces_from_a_path_head() -> None:
    """With no path-glob phrase, a path head costs no extra evidence."""
    spec = parse_policy(_FORCE_PUSH_GATE, source="test.yml")
    tail = " " + "y" * 5000

    path_headed = hook_cli._prepare_hook_commands(["./a" + tail], spec)
    bare_headed = hook_cli._prepare_hook_commands(["a" + tail], spec)

    assert path_headed is not None
    assert bare_headed is not None
    assert len(path_headed) == len(bare_headed)
    assert sum(map(len, path_headed)) == sum(map(len, bare_headed))


def test_an_oversize_command_of_path_headed_segments_fits_the_aggregate_cap() -> None:
    """600 long `./a` segments stay under the aggregate cap without a path-glob phrase.

    An extra piece per segment would double the submitted evidence past the cap,
    which submits no command evidence at all.
    """
    spec = parse_policy(_FORCE_PUSH_GATE, source="test.yml")
    segment = "./a " + "y" * 3000 + ";"

    prepared = hook_cli._prepare_hook_commands([segment * 600], spec)

    assert prepared is not None
    assert len(prepared) == 600
    assert sum(map(len, prepared)) < hook_cli._HOOK_MAX_TOTAL_COMMAND_CHARS


def test_prepare_hook_commands_bounds_raw_length(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = parse_policy(_FORCE_PUSH_GATE, source="test.yml")
    command = _heredoc_then("git status", filler="body\n", count=10_000)
    monkeypatch.setattr(hook_cli, "_HOOK_MAX_RAW_COMMAND_CHARS", len(command))

    assert hook_cli._prepare_hook_commands([command], spec) == ["cat '<<EOF'", "git status"]
    assert hook_cli._prepare_hook_commands([command, "git status"], spec) is None
    assert f"exceeds the {len(command):,} raw character limit" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "phrase", "notice"),
    [
        pytest.param(
            "/" + "a" * 4097 + " push --force", "git push --force", "executable basename cannot fit", id="head"
        ),
        pytest.param("echo " + "a" * 5000, "'' push", "phrase starts with an empty token", id="empty-phrase-head"),
    ],
)
def test_prepare_hook_commands_rejects_unrepresentable_evidence(
    command: str, phrase: str, notice: str, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = parse_policy(_FORCE_PUSH_GATE.replace("git push --force", phrase), source="test.yml")
    assert hook_cli._prepare_hook_commands([command], spec) is None
    assert notice in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "exit_code"),
    [
        pytest.param("echo " + "x" * 5000 + " /usr/bin/make lint", 2, id="after-oversize-argument"),
        pytest.param("echo " + "word " * 815 + "/usr/bin/make lint", 2, id="later-window"),
        pytest.param("/usr/bin/make lint " + "word " * 900, 0, id="real-executable"),
    ],
)
def test_stop_required_command_preserves_executable_position(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path, command: str, exit_code: int
) -> None:
    _guardrail_path(repo).write_text(
        'schema_version: "1.0"\npolicy:\n  id: test\ngates:\n'
        "  - id: require-lint\n"
        "    type: command_if_changed\n"
        "    runs: [stop.session]\n"
        "    enforcement: required\n"
        "    when_changed: [README.md]\n"
        "    require: [make lint]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(hook_cli, "_hook_collect_changed_paths", lambda root: ["README.md"])
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(_transcript_line(command=command) + "\n", encoding="utf-8")
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}

    result = _invoke(payload, harness="claude-code")

    assert result.exit_code == exit_code, result.output
    assert ("require-lint" in result.output) == (exit_code == 2)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("command_count", [998, 1000])
def test_prepare_hook_commands_checks_comparison_budget(
    split: bool, command_count: int, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = parse_policy(
        _FORCE_PUSH_GATE.replace(
            '["git push --force"]', json.dumps(["git push --force", *(f"forbidden{i}" for i in range(500))])
        ),
        source="test.yml",
    )
    commands = ["git push --force", *(f"echo item{i}" for i in range(command_count - 1))]
    submitted = [*commands, commands[-1], commands[-2]]
    if split:
        submitted[0] += " " + "x" * 5000

    prepared = hook_cli._prepare_hook_commands(submitted, spec)

    if command_count == 1000:
        assert prepared is None
        assert "501,000 phrase/command comparisons" in capsys.readouterr().err
    else:
        assert prepared == [*commands, commands[-1], commands[-2]]


@pytest.mark.parametrize("token_count", [1999, 2001])
def test_prepare_hook_commands_checks_match_work(token_count: int, capsys: pytest.CaptureFixture[str]) -> None:
    phrase = " ".join(["a"] * 500)
    spec = parse_policy(
        _FORCE_PUSH_GATE.replace("git push --force", phrase) + "  - id: run-after-change\n"
        "    type: command_if_changed\n"
        "    runs: [stop.session]\n"
        "    enforcement: required\n"
        "    when_changed: ['spec.yml']\n"
        f"    require: [{phrase!r}]\n",
        source="test.yml",
    )
    commands = [" ".join(["b"] * 1000), " ".join(["b"] * (token_count - 1000))]

    prepared = hook_cli._prepare_hook_commands(commands, spec)

    if token_count == 2001:
        assert prepared is None
        assert "2,001,000 command match operations" in capsys.readouterr().err
    else:
        assert prepared == commands


@pytest.mark.parametrize("limit", ["command", "character"])
def test_prepare_hook_commands_stops_generating_pieces_at_budget(
    limit: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    phrase = " ".join(["a"] * 2047)
    spec = parse_policy(_FORCE_PUSH_GATE.replace("git push --force", phrase), source="test.yml")
    if limit == "command":
        monkeypatch.setattr(hook_cli, "_HOOK_MAX_COMMANDS", 5)
    pieces_of_segment = hook_cli._pieces_of_segment
    produced = 0
    max_pieces = min(hook_cli._HOOK_MAX_COMMANDS, hook_cli._HOOK_MAX_TOTAL_COMMAND_CHARS // len(phrase))

    def counted_pieces(
        tokens: list[str], *, overlap: int, head_overlap: int | None = None, path_globs: Any = None
    ) -> Iterator[str]:
        nonlocal produced
        for piece in pieces_of_segment(tokens, overlap=overlap, head_overlap=head_overlap, path_globs=path_globs):
            produced += 1
            assert produced <= max_pieces + 1
            yield piece

    monkeypatch.setattr(hook_cli, "_pieces_of_segment", counted_pieces)

    assert hook_cli._prepare_hook_commands(["a " * 500_000], spec) is None
    assert produced == max_pieces + 1
    assert f"{limit} limit" in capsys.readouterr().err


def test_a_literal_only_policy_streams_the_ranges_of_a_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A policy with no glob phrase yields each range instead of building the whole run first.

    The aggregate limits bound pieces, not the ranges behind them, and this
    command's 2,046-token overlap makes about 250,000 ranges. Only six pieces
    reach the consumer before the command limit stops it, so a run built whole
    before the first yield pays for ranges nothing reads.
    """
    phrase = " ".join(["a"] * 2047)
    spec = parse_policy(_FORCE_PUSH_GATE.replace("git push --force", phrase), source="test.yml")
    monkeypatch.setattr(hook_cli, "_HOOK_MAX_COMMANDS", 5)
    ranges_of_run = hook_cli._ranges_of_run
    built = 0

    def counted_ranges(quoted_run: list[str], *, run_index: int, overlap: int) -> Iterator[tuple[int, int, str]]:
        nonlocal built
        for span in ranges_of_run(quoted_run, run_index=run_index, overlap=overlap):
            built += 1
            yield span

    monkeypatch.setattr(hook_cli, "_ranges_of_run", counted_ranges)

    assert hook_cli._prepare_hook_commands(["a " * 500_000], spec) is None
    assert built == hook_cli._HOOK_MAX_COMMANDS + 1
    assert "command limit" in capsys.readouterr().err


def test_a_phrase_longer_than_the_cap_does_not_pass_a_required_gate_silently(repo: Path) -> None:
    """What still cannot be matched inside a shorter piece fails closed, visibly."""
    phrase = "a" * (hook_cli._HOOK_MAX_COMMAND_LENGTH + 1)
    _guardrail_path(repo).write_text(
        'schema_version: "1.0"\npolicy:\n  id: test\ngates:\n'
        "  - id: no-long-word\n"
        "    type: command\n"
        "    runs: [pre_tool_use.command]\n"
        "    enforcement: required\n"
        f"    forbidden: [{phrase!r}]\n",
        encoding="utf-8",
    )
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": phrase},
    }
    result = _invoke(payload, harness="claude-code")
    assert result.exit_code == 2, result.output
    assert "phrase is too long" in result.output
    assert "systemMessage" in result.stdout


@pytest.mark.parametrize("argument", ["a" * 4094, "a" * 4095, "a" * 4096, "é" * 5000])
def test_a_long_argument_does_not_block_an_unrelated_required_gate(repo: Path, argument: str) -> None:
    """A long argument is not a forbidden phrase, so quoting it past the cap does not fail the gate closed."""
    _guardrail_path(repo).write_text(_FORCE_PUSH_GATE, encoding="utf-8")
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": f"echo {argument}"},
    }
    result = _invoke(payload, harness="claude-code")
    assert result.exit_code == 0, result.output
    assert "phrase is too long" not in result.output
    assert "cannot be checked" not in result.output


def test_command_notice_and_advisory_warning_share_one_message(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_FORCE_PUSH_GATE.replace("required", "advisory"), encoding="utf-8")
    monkeypatch.setattr(hook_cli, "_HOOK_MAX_RAW_COMMAND_CHARS", 1)

    result = _invoke(
        {
            "hook_event_name": "PreToolUse",
            "cwd": str(repo),
            "tool_name": "Bash",
            "tool_input": {"command": "echo hello"},
        },
        harness="claude-code",
    )

    assert result.exit_code == 0, result.output
    message = _system_message(result)
    assert "raw character limit" in message
    assert "advisory warning(s)" in message
    assert "no-force-push" in message
    assert "raw character limit" in result.stderr


def test_stop_event_submits_a_command_after_a_long_heredoc(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """The Stop transcript scan keeps a command that follows a long heredoc."""

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    command = _heredoc_then("npm test")
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(_transcript_line(command=command) + "\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert "npm test" in captured["commands"]
    assert "checking only the first" not in result.output


def test_pretooluse_ignores_a_bash_call_with_no_command(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    called = False

    def fake_check(*args: object, **kwargs: Any) -> PolicyCheckResult:
        nonlocal called
        called = True
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "PreToolUse", "cwd": str(repo), "tool_name": "Bash", "tool_input": {}}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert not called


def test_stop_event_blocks_on_git_status(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        # -z's real shape: NUL-delimited, no trailing newline per record.
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=" M CHANGELOG.md\0", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [{"gate_id": "g", "enforcement": "required", "outcome": "fail", "message": "no"}],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo)}
    result = _invoke(payload)
    assert result.exit_code == 2, result.output
    assert captured["paths"] == ["CHANGELOG.md"]


def test_stop_event_evaluates_locally_and_blocks_on_git_status(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """The full Stop-event pipeline: real Git evidence collection feeding the

    real `run_policy_check`, with no `check_policy` stub standing in. Every
    other Stop-event test in this module mocks that seam to reach the
    transport behavior it is about; this one proves evidence collection and
    evaluation are wired together end to end.
    """
    _guardrail_path(repo).write_text(
        'schema_version: "1.0"\npolicy:\n  id: test\ngates:\n'
        "  - id: g\n    type: path\n"
        "    runs: [pre_tool_use.edit_target, stop.working_tree]\n    enforcement: required\n"
        '    forbidden: ["CHANGELOG.md"]\n    message: forbidden\n',
        encoding="utf-8",
    )

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=" M CHANGELOG.md\0", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    payload = {"hook_event_name": "Stop", "cwd": str(repo)}
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(payload))
    assert result.exit_code == 2, result.output
    assert "forbidden" in result.output


def _transcript_line(
    *,
    command: str | None = None,
    edit_path: str | None = None,
    text: str | None = None,
    side_chain: bool = False,
    tool_use_id: str = "toolu_1",
) -> str:
    """One JSONL line shaped like a real Claude Code transcript record."""
    content: list[dict[str, Any]]
    if command is not None:
        content = [{"type": "tool_use", "id": tool_use_id, "name": "Bash", "input": {"command": command}}]
    elif edit_path is not None:
        content = [{"type": "tool_use", "id": tool_use_id, "name": "Edit", "input": {"file_path": edit_path}}]
    else:
        content = [{"type": "text", "text": text or "hello"}]
    record = {
        "type": "assistant",
        "isSidechain": side_chain,
        "message": {"role": "assistant", "content": content},
    }
    return json.dumps(record)


def _tool_result_line(*, tool_use_id: str, is_error: bool, content: str) -> str:
    """One JSONL line shaped like a real Claude Code tool_result record.

    Confirmed against a real transcript: a PreToolUse denial's `content` is a
    bare string like "PreToolUse:Bash hook error: [...]: {...}", not a list
    of content blocks.
    """
    record = {
        "type": "user",
        "isSidechain": False,
        "message": {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "is_error": is_error, "content": content}],
        },
    }
    return json.dumps(record)


def test_stop_event_submits_commands_collected_from_the_transcript(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                _transcript_line(text="thinking..."),
                _transcript_line(command="make postman"),
                _transcript_line(command="git status"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] == ["make postman", "git status"]


def test_stop_event_excludes_sidechain_commands(monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path) -> None:
    """A subagent's own Bash calls (isSidechain: true) are not this policy's own agent's."""

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                _transcript_line(command="make postman"),
                _transcript_line(command="rm -rf /", side_chain=True),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] == ["make postman"]


def test_stop_event_excludes_a_command_a_pretooluse_hook_denied(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """A denied `npm install` followed by an allowed `pnpm install` must not

    keep failing every later Stop for an attempt that never executed: the
    transcript records the denied call as a tool_use like any other, and the
    only trace of the denial is the paired tool_result naming the same
    tool_use_id, is_error, with content matching a PreToolUse hook block.
    """

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                _transcript_line(command="npm install", tool_use_id="toolu_denied"),
                _tool_result_line(
                    tool_use_id="toolu_denied",
                    is_error=True,
                    content="PreToolUse:Bash hook error: [otari hook]: otari hook: blocked (claude-code, PreToolUse)",
                ),
                _transcript_line(command="pnpm install", tool_use_id="toolu_allowed"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] == ["pnpm install"]


def test_stop_event_excludes_a_command_that_ran_before_a_later_edit(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """`make lint` run, then the file edited again with no re-run, must not

    read as validation of the current working tree: the command is in the
    session's history, but it never checked the code the edit produced.
    """

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                _transcript_line(command="make lint", tool_use_id="toolu_lint"),
                _transcript_line(edit_path="src/gateway/cli.py", tool_use_id="toolu_edit"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] == []


def test_stop_event_includes_a_command_that_ran_after_the_last_edit(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """A re-run after the edit is real validation of the current tree and stays in evidence."""

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                _transcript_line(edit_path="src/gateway/cli.py", tool_use_id="toolu_edit"),
                _transcript_line(command="make lint", tool_use_id="toolu_lint"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] == ["make lint"]


def test_stop_event_does_not_let_a_denied_edit_invalidate_prior_evidence(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """A PreToolUse-denied edit never touched the working tree, so it must not

    reset what "after the last edit" means: the same reasoning already
    applied to a denied Bash call's own evidence.
    """

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                _transcript_line(command="make lint", tool_use_id="toolu_lint"),
                _transcript_line(edit_path="CHANGELOG.md", tool_use_id="toolu_denied_edit"),
                _tool_result_line(
                    tool_use_id="toolu_denied_edit",
                    is_error=True,
                    content="PreToolUse:Edit hook error: [otari hook]: otari hook: blocked (claude-code, PreToolUse)",
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] == ["make lint"]


def test_stop_event_includes_a_command_that_ran_but_exited_nonzero(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """A command that actually ran, and merely failed, is not a PreToolUse

    denial: excluding every is_error tool_result regardless of content would
    let a forbidden command that happened to also fail evade command,
    the opposite of what excluding a denial is for.
    """

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                _transcript_line(command="npm install", tool_use_id="toolu_ran"),
                _tool_result_line(tool_use_id="toolu_ran", is_error=True, content="npm error code ENOENT"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] == ["npm install"]


def test_stop_event_submits_no_commands_when_aggregate_evidence_is_oversize(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """Per-command truncation alone doesn't bound the total: 501 commands,

    each safely under the per-command cap, already clear the Hook Server's
    own aggregate _MAX_TOTAL_COMMAND_CHARS. Submitting an arbitrary subset
    (dropping the oldest) risks a false pass or false fail on whichever
    command that subset happened to lose, so this submits no command
    evidence at all (None) rather than a partial one: a required
    command/command_if_changed gate then resolves unknown and blocks,
    instead of risking either outcome on data known to be incomplete.
    """

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    # Index at the front, comfortably under _HOOK_MAX_COMMAND_LENGTH per
    # command (4008 chars), so only the aggregate bound is exercised here.
    lines = [_transcript_line(command=f"cmd{i:04d} " + "x" * 4000, tool_use_id=f"toolu_{i}") for i in range(501)]
    transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] is None
    assert "submitting no command evidence" in result.output


@pytest.mark.parametrize(
    ("raw_lines", "expected"),
    [
        pytest.param(["  {line}", "{line}\t "], ["ls", "ls"], id="surrounding-whitespace"),
        pytest.param(["", "   ", "\t", "{line}"], ["ls"], id="blank-lines"),
        pytest.param(["{line} garbage", "{line}{line}", "{line}\x00"], [], id="trailing-garbage"),
        pytest.param(["{line}, {line}", "{line} {line}"], [], id="two-values"),
        pytest.param(["[1, 2]", "42", '"str"', "null", "true", "[{{}}]"], [], id="non-object-values"),
        pytest.param(["{{not json", "{{", "\ufeff{line}", "{line}", "nan"], ["ls"], id="invalid-json"),
        pytest.param(['{{"message": {{"content": [{{"type": "text"}}]}}}}', "{line}"], ["ls"], id="no-commands"),
    ],
)
def test_collect_transcript_commands_parses_the_same_lines(
    tmp_path: Path, raw_lines: list[str], expected: list[str]
) -> None:
    """Which lines parse and which are skipped is part of the collector's contract."""
    line = _transcript_line(command="ls")
    transcript = tmp_path / "session.jsonl"
    transcript.write_text("\n".join(raw.format(line=line) for raw in raw_lines) + "\n", encoding="utf-8")
    assert hook_cli._hook_collect_transcript_commands(transcript) == expected


def test_stop_event_submits_no_commands_when_there_are_too_many(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """Same reasoning as the aggregate-characters bound, for the count bound:

    an arbitrary subset of way too many commands is not evidence a required
    gate should trust either.
    """

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    lines = [
        _transcript_line(command=f"cmd{i}", tool_use_id=f"toolu_{i}") for i in range(hook_cli._HOOK_MAX_COMMANDS + 1)
    ]
    transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] is None
    assert "submitting no command evidence" in result.output


def test_stop_event_submits_no_commands_when_transcript_path_is_missing(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    """No transcript_path at all submits None (unresolved), not `[]` (collected, none)."""

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] is None


def test_stop_event_submits_no_commands_when_transcript_is_unreadable(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    missing_transcript = tmp_path / "does-not-exist.jsonl"
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(missing_transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] is None


def test_stop_event_skips_a_malformed_transcript_line(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(["not json at all", _transcript_line(command="make postman")]) + "\n", encoding="utf-8"
    )
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] == ["make postman"]


def test_stop_event_skips_a_bash_call_whose_input_is_not_a_mapping(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """A tool_use block's `input` is a mapping in every real transcript, but this

    reads a caller-controlled file it does not otherwise validate; a line
    that deviates (input as a bare string, say) must be skipped like any
    other malformed line, not crash the whole Stop event with an
    AttributeError from treating a non-dict as one.
    """

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    malformed = json.dumps(
        {
            "type": "assistant",
            "isSidechain": False,
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": "not-a-mapping"}],
            },
        }
    )
    transcript.write_text("\n".join([malformed, _transcript_line(command="make postman")]) + "\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["commands"] == ["make postman"]


def test_pretooluse_submits_a_posix_relative_path(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """A nested target is submitted "/"-separated, whatever the platform.

    A forbidden glob is a repo-relative POSIX path and the evaluator splits it
    on "/", so a WindowsPath's native ``docs\\foo.md`` spelling would match
    nothing and every PreToolUse gate would pass on Windows. This asserts the
    separator directly rather than the equality alone, so the intent survives a
    reader on a POSIX box, where ``str()`` and ``as_posix()`` agree and only a
    Windows run can tell the two apart.
    """
    nested = repo / "docs" / "guide" / "page.md"
    nested.parent.mkdir(parents=True)
    nested.write_text("x", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(nested)},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    submitted = captured["paths"]
    assert submitted == ["docs/guide/page.md"]
    assert "\\" not in submitted[0]


def test_stop_event_parses_a_rename_as_its_new_path(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """-z reports a rename/copy as two consecutive tokens: new path, then old path."""
    captured: dict[str, Any] = {}

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="R  renamed.txt\0original.txt\0", stderr="")

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)})
    assert result.exit_code == 0, result.output
    assert captured["paths"] == ["renamed.txt"]


def test_stop_event_does_not_misparse_a_filename_containing_an_arrow(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    """An untracked file literally named 'a -> b.txt' is one token, not a false rename.

    The old human-readable-format parser split any entry containing the
    substring " -> " as though it were a rename's "old -> new", which would
    have truncated this filename to whatever followed the last " -> " in it.
    """
    captured: dict[str, Any] = {}

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="?? weird -> name.txt\0", stderr="")

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)})
    assert result.exit_code == 0, result.output
    assert captured["paths"] == ["weird -> name.txt"]


def test_stop_event_reports_a_non_ascii_filename_unescaped(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """-z never quotes/octal-escapes a path, unlike the human-readable format."""
    captured: dict[str, Any] = {}

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="?? café.txt\0", stderr="")

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)})
    assert result.exit_code == 0, result.output
    assert captured["paths"] == ["café.txt"]


def test_stop_event_does_not_block_when_git_status_fails(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="not a git repository")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)})
    assert result.exit_code == 0, result.output
    message = _system_message(result)
    assert "could not read Git state" in message
    assert "no gate is being enforced" in message


def test_unrecognized_event_is_a_no_op(repo: Path) -> None:
    result = _invoke({"hook_event_name": "PostToolUse", "cwd": str(repo)})
    assert result.exit_code == 0, result.output


def test_no_policy_file_is_a_no_op(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)})
    assert result.exit_code == 0, result.output
    # Silent, not merely passing: this command runs on every tool call, so a
    # repo that simply has no policy must not say anything at all.
    assert result.output == ""


def test_a_non_utf8_policy_file_does_not_block(tmp_path: Path) -> None:
    """`gates_file.is_file()` does not guarantee the read right after it succeeds

    (a race, a permissions change, a non-UTF-8 file): an uncaught
    `UnicodeDecodeError` there used to exit `otari hook` nonzero before any
    gate was evaluated, breaking the fail-open contract every other
    evidence-collection failure in this command already has.
    """
    (tmp_path / ".git").mkdir()
    _guardrail_path(tmp_path).write_bytes(b'schema_version: "1.0"\npolicy:\n  id: x\n# caf\xe9\ngates: []\n')
    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)})
    assert result.exit_code == 0, result.output
    assert "could not read" in result.output


def test_outside_a_git_repo_is_a_no_op(tmp_path: Path) -> None:
    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)})
    assert result.exit_code == 0, result.output


def test_malformed_stdin_is_a_no_op() -> None:
    result = CliRunner().invoke(hook_cli.hook, [], input="not json")
    assert result.exit_code == 0, result.output


def test_a_required_gate_blocks_with_no_server_and_no_credential(repo: Path) -> None:
    """The one test here that evaluates for real, with no `check_policy` stub.

    Every other test in this module mocks that seam to reach the transport
    behavior it is about; this one walks the whole path, so the default mode
    is covered end to end rather than only through its mock.
    """
    _guardrail_path(repo).write_text(
        'schema_version: "1.0"\npolicy:\n  id: test\ngates:\n'
        "  - id: g\n    type: path\n"
        "    runs: [pre_tool_use.edit_target, stop.working_tree]\n    enforcement: required\n"
        '    forbidden: ["CHANGELOG.md"]\n    message: forbidden\n',
        encoding="utf-8",
    )
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "CHANGELOG.md")},
    }
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(payload))
    assert result.exit_code == 2, result.output
    assert "forbidden" in result.output


def test_malformed_local_policy_does_not_block(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """The local evaluation path's own fail-open contract: a guardrail this

    build cannot parse must report and exit 0, the same as every other
    evidence-collection failure this command handles, not raise.
    """
    _guardrail_path(repo).write_text("not: valid: yaml: at: all:\n  - [", encoding="utf-8")
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "CHANGELOG.md")},
    }
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(payload))
    assert result.exit_code == 0, result.output
    assert "could not load" in result.output


def test_a_gate_dict_missing_display_fields_does_not_crash() -> None:
    """Formatting a failing gate reads fields the step that built it did not.

    A field added where `failing` is built but missed here would raise
    KeyError outside this command's fail-open protection, surfacing as a
    traceback in place of the message it promises.
    """
    summary = hook_cli._failing_summary([{"outcome": "fail"}])

    assert "?" in summary
    assert "(no message)" in summary


def test_a_local_evaluation_error_does_not_block_and_says_so(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    def raise_check_error(*args: object, **kwargs: object) -> None:
        raise PolicyCheckError("evidence over a limit")

    monkeypatch.setattr(hook_cli, "check_policy", raise_check_error)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "CHANGELOG.md")},
    }
    result = CliRunner().invoke(
        hook_cli.hook, [], input=json.dumps(payload), env={"OTARI_URL": None, "OTARI_API_KEY": None}
    )
    assert result.exit_code == 0, result.output
    message = _system_message(result)
    assert "could not evaluate" in message
    assert "no gate is being enforced" in message


def test_strip_judge_code_fence_recovers_json_wrapped_in_a_json_fence() -> None:
    fenced = '```json\n{"outcome": "pass", "reasoning": "fine"}\n```'
    assert hook_cli._hook_strip_judge_code_fence(fenced) == '{"outcome": "pass", "reasoning": "fine"}'


def test_strip_judge_code_fence_recovers_json_wrapped_in_a_bare_fence() -> None:
    fenced = '```\n{"outcome": "pass", "reasoning": "fine"}\n```'
    assert hook_cli._hook_strip_judge_code_fence(fenced) == '{"outcome": "pass", "reasoning": "fine"}'


def test_strip_judge_code_fence_leaves_unfenced_json_unchanged() -> None:
    unfenced = '{"outcome": "pass", "reasoning": "fine"}'
    assert hook_cli._hook_strip_judge_code_fence(unfenced) == unfenced


_JUDGE_GATES_YAML = (
    "schema_version: '1.0'\n"
    "policy:\n  id: test\n"
    "gates:\n"
    "  - id: follows-pattern\n"
    "    type: judge\n"
    "    runs: [stop.session]\n"
    "    enforcement: advisory\n"
    "    rubric: Does this change follow the repository's error-handling conventions?\n"
    "    message: Does not follow the pattern.\n"
)


@pytest.fixture
def judge_repo(tmp_path: Path) -> Path:
    (tmp_path / ".git").mkdir()
    _guardrail_path(tmp_path).write_text(_JUDGE_GATES_YAML, encoding="utf-8")
    return tmp_path


def _git_status_and_diff_run(git_status_stdout: str = "", git_diff_stdout: str = "") -> Any:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=git_status_stdout, stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=git_diff_stdout, stderr="")
        raise AssertionError(f"unexpected subprocess.run call before claude -p: {cmd}")

    return fake_run


def test_stop_event_submits_a_judge_verdict_from_claude_p(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path, tmp_path: Path
) -> None:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="+ changed line\n", stderr="")
        if cmd[0] == "/usr/bin/claude":
            assert cmd[1:3] == ["--model", hook_cli._HOOK_JUDGE_DEFAULT_MODEL], (
                "a judge call defaults to the cheaper model, not the session's own"
            )
            assert cmd[3:6] == ["--tools", "", "--strict-mcp-config"], (
                "a judge call never needs a tool or an MCP server, and its prompt embeds "
                "attacker-influenceable diff/transcript text that must not reach either"
            )
            assert cmd[-1] == "-p" and "input" in kwargs, (
                "the prompt goes over stdin, not as a trailing argv element: an embedded "
                "NUL byte (which a diff or transcript can carry) raises ValueError as an argv "
                "element but not as stdin input"
            )
            assert kwargs.get("cwd") == hook_cli._hook_judge_workdir(), (
                "must run outside the repo it is judging, or its own Stop hook "
                "(this same otari hook command) recurses into itself"
            )
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=json.dumps({"outcome": "fail", "reasoning": "does not match"}),
                stderr="",
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    transcript = tmp_path / "session.jsonl"
    transcript.write_text(_transcript_line(text="did some work") + "\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": False,
                "results": [
                    {
                        "gate_id": "follows-pattern",
                        "enforcement": "advisory",
                        "outcome": "fail",
                        "message": "Does not follow the pattern.",
                    }
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(judge_repo), "transcript_path": str(transcript)}
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["judge_results"] == [
        JudgeVerdict(gate_id="follows-pattern", outcome="fail", reasoning="does not match")
    ]


def test_stop_event_locally_evaluates_a_judge_verdict_and_warns(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path, tmp_path: Path
) -> None:
    """The judge-gate flow with no `check_policy` stub: the collected verdict

    must reach `run_policy_check` and come back as an advisory, non-blocking
    `systemMessage`, not just get built correctly
    (`test_stop_event_submits_a_judge_verdict_from_claude_p` covers that half).
    """

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="+ changed line\n", stderr="")
        if cmd[0] == "/usr/bin/claude":
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps({"outcome": "fail", "reasoning": "does not match"}), stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    transcript = tmp_path / "session.jsonl"
    transcript.write_text(_transcript_line(text="did some work") + "\n", encoding="utf-8")

    payload = {"hook_event_name": "Stop", "cwd": str(judge_repo), "transcript_path": str(transcript)}
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(payload))
    assert result.exit_code == 0, result.output
    stdout_payload = json.loads(result.stdout)
    assert "does not match" in stdout_payload["systemMessage"]


def test_judge_model_is_overridable_via_flag(monkeypatch: pytest.MonkeyPatch, judge_repo: Path) -> None:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[0] == "/usr/bin/claude":
            assert cmd[1:3] == ["--model", "claude-sonnet-5"]
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)
    monkeypatch.setattr(hook_cli, "check_policy", lambda *a, **k: _verdict({"blocked": False, "results": []}))

    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo)}, judge_model="claude-sonnet-5")
    assert result.exit_code == 0, result.output


def test_judge_dry_run_never_calls_claude_but_still_counts_and_logs(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path
) -> None:
    """--judge-dry-run runs the whole applicability/diff/transcript pipeline for real,

    but skips the actual `claude -p` call: `shutil.which("claude")` and
    `subprocess.run` for `claude` must never be reached, yet the submitted
    verdict still carries a reasoning that estimates the prompt size, and the
    audit log still gets both the "invoking" and the completed line (so
    counting log lines tells you how many real calls this would have made).
    """

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="+ changed line\n", stderr="")
        raise AssertionError(f"claude must never be invoked in a dry run: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    def fake_which(name: str) -> str | None:
        raise AssertionError("shutil.which('claude') must never be called in a dry run")

    monkeypatch.setattr(shutil, "which", fake_which)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    args = ["--judge-dry-run"]
    result = CliRunner().invoke(
        hook_cli.hook, args, input=json.dumps({"hook_event_name": "Stop", "cwd": str(judge_repo)})
    )
    assert result.exit_code == 0, result.output

    [judge_result] = captured["judge_results"]
    assert judge_result.gate_id == "follows-pattern"
    assert judge_result.outcome == "error"
    assert "--judge-dry-run" in judge_result.reasoning
    assert "tokens estimated" in judge_result.reasoning

    log_lines = hook_cli._hook_judge_log_path().read_text(encoding="utf-8").splitlines()
    assert sum(1 for line in log_lines if "outcome=invoking" in line) == 1
    assert sum(1 for line in log_lines if "detail=" in line) == 1


def test_stop_event_parses_a_verdict_wrapped_in_a_markdown_code_fence(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path
) -> None:
    """A real `claude -p --model claude-haiku-4-5-20251001` call, prompted with this exact

    "no markdown fence" instruction, still wrapped its JSON verdict in a
    ```json fence (confirmed manually against the real CLI). Parsing this
    as a failure would report "error" on what was, in substance, a
    perfectly good verdict, so `_hook_strip_judge_code_fence` must recover it.
    """

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[0] == "/usr/bin/claude":
            fenced = (
                '```json\n{"outcome": "fail", "reasoning": "The comment narrates the change '
                'itself rather than explaining non-obvious logic."}\n```\n'
            )
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=fenced, stderr="")
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo)})
    assert result.exit_code == 0, result.output
    assert captured["judge_results"] == [
        JudgeVerdict(
            gate_id="follows-pattern",
            outcome="fail",
            reasoning="The comment narrates the change itself rather than explaining non-obvious logic.",
        )
    ]


def test_stop_event_reports_error_when_claude_is_not_on_path(monkeypatch: pytest.MonkeyPatch, judge_repo: Path) -> None:
    monkeypatch.setattr(subprocess, "run", _git_status_and_diff_run())
    monkeypatch.setattr(shutil, "which", lambda name: None)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo)})
    assert result.exit_code == 0, result.output
    assert captured["judge_results"] == [
        JudgeVerdict(
            gate_id="follows-pattern",
            outcome="error",
            reasoning="none of the configured judge CLI(s) were found on PATH: claude",
        )
    ]


def test_stop_event_reports_error_when_claude_p_output_is_not_valid_json(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path
) -> None:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[0] == "/usr/bin/claude":
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="Sure, I'll check that.", stderr="")
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo)})
    assert result.exit_code == 0, result.output
    [judge_result] = captured["judge_results"]
    assert judge_result.gate_id == "follows-pattern"
    assert judge_result.outcome == "error"
    assert "not return valid JSON" in judge_result.reasoning


def test_stop_event_warns_when_the_diff_is_truncated(monkeypatch: pytest.MonkeyPatch, judge_repo: Path) -> None:
    oversize_diff = "x" * (hook_cli._HOOK_JUDGE_MAX_DIFF_CHARS + 1)

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=oversize_diff, stderr="")
        if cmd[0] == "/usr/bin/claude":
            prompt = str(kwargs.get("input"))
            assert "... (diff truncated)" in prompt
            assert oversize_diff not in prompt, "the prompt must not carry the whole oversize diff"
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)
    monkeypatch.setattr(hook_cli, "check_policy", lambda *a, **k: _verdict({"blocked": False, "results": []}))

    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo)})
    assert result.exit_code == 0, result.output
    assert "diff is" in result.output
    assert "over the" in result.output


def test_stop_event_warns_when_the_transcript_is_truncated(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path, tmp_path: Path
) -> None:
    transcript = tmp_path / "session.jsonl"
    big_text = "x" * (hook_cli._HOOK_JUDGE_MAX_TRANSCRIPT_CHARS + 1)
    transcript.write_text(_transcript_line(text=big_text) + "\n", encoding="utf-8")

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[0] == "/usr/bin/claude":
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)
    monkeypatch.setattr(hook_cli, "check_policy", lambda *a, **k: _verdict({"blocked": False, "results": []}))

    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo), "transcript_path": str(transcript)})
    assert result.exit_code == 0, result.output
    assert "transcript is" in result.output
    assert "over the" in result.output


def test_judge_transcript_extraction_keeps_only_assistant_text(tmp_path: Path) -> None:
    """A judge gate's transcript evidence is the assistant's own `text` replies,

    never a `tool_use`/`tool_result` payload (a Bash call's own stdout, a
    Read's file contents, ...): bytes that dominate a raw transcript's size
    but carry no "why was this change made" signal, and are why the flat
    char cap needed a real ratio measurement (see
    `_HOOK_JUDGE_MAX_TRANSCRIPT_CHARS`'s own comment). A sidechain (subagent)
    turn is excluded too, same as command evidence.
    """
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(
        "\n".join(
            [
                _transcript_line(text="Adding a helper for p95 latency."),
                _transcript_line(command="cat very-large-file.txt"),
                _tool_result_line(tool_use_id="toolu_1", is_error=False, content="x" * 10_000),
                _transcript_line(text="Done.", side_chain=True),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    extracted = hook_cli._hook_extract_judge_transcript(transcript)
    assert extracted == "Adding a helper for p95 latency."


def test_judge_transcript_extraction_returns_empty_for_an_unreadable_file(tmp_path: Path) -> None:
    assert hook_cli._hook_extract_judge_transcript(tmp_path / "missing.jsonl") == ""


def test_judge_workdir_is_not_the_repo_being_judged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A judge call's own `cwd` is never the caller's repo, or a real early version of

    this recurses into itself: that repo's own `.claude/settings.local.json`
    registers `otari hook` for `Stop`, so an unguarded call whose own `Stop`
    hook is this same command triggers it again.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    workdir = hook_cli._hook_judge_workdir()
    assert workdir == tmp_path / ".otari" / "judge-workdir"
    assert workdir.is_dir()
    assert workdir != tmp_path


def test_stop_event_bounds_judge_reasoning_and_a_required_gate_still_blocks(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path
) -> None:
    """An oversize `reasoning` is truncated before it ever reaches `judge_results`, or

    it would 422 the whole `/hooks/check` request server-side
    (`JudgeVerdictRequest.reasoning`, capped at the same
    `_HOOK_MAX_JUDGE_REASONING_LENGTH`), and this command's own fail-open
    handling for a rejected request would then silently skip every other
    gate in the same policy along with it, mechanical and required ones
    included. Modeled here by a mocked response that still reports `blocked`
    (standing in for a required gate the real server would have evaluated
    independently): a bug that dropped the whole request on the floor would
    never reach that response at all.
    """
    oversize_reasoning = "x" * (hook_cli._HOOK_MAX_JUDGE_REASONING_LENGTH + 1)

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[0] == "/usr/bin/claude":
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout=json.dumps({"outcome": "fail", "reasoning": oversize_reasoning}),
                stderr="",
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [
                    {
                        "gate_id": "some-other-required-gate",
                        "enforcement": "required",
                        "outcome": "fail",
                        "message": "m",
                    }
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo)})
    assert result.exit_code == 2, result.output

    [judge_result] = captured["judge_results"]
    assert len(judge_result.reasoning) == hook_cli._HOOK_MAX_JUDGE_REASONING_LENGTH


def test_stop_event_survives_a_judge_setup_failure_and_still_blocks(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path
) -> None:
    """`_hook_judge_workdir()`'s own `mkdir` (permissions, disk full) or the

    subprocess launch itself can raise `OSError`, and an embedded NUL byte
    in the diff or transcript raises `ValueError`; both used to propagate
    uncaught, exiting `otari hook` before any gate was evaluated and
    taking every other gate in the same policy, mechanical and required
    ones included, down with it. Modeled the same way as the oversize-
    reasoning test above: a mocked response that still reports `blocked`
    proves the request was actually submitted, which a crash before this
    point would never let happen.
    """

    def fake_workdir() -> Path:
        raise OSError("Permission denied: ~/.otari/judge-workdir")

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)
    monkeypatch.setattr(hook_cli, "_hook_judge_workdir", fake_workdir)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [
                    {
                        "gate_id": "some-other-required-gate",
                        "enforcement": "required",
                        "outcome": "fail",
                        "message": "m",
                    }
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo)})
    assert result.exit_code == 2, result.output

    [judge_result] = captured["judge_results"]
    assert judge_result.outcome == "error"
    assert "permission denied" in judge_result.reasoning.lower()


def test_stop_event_never_calls_the_model_when_diff_collection_fails(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path
) -> None:
    """`_hook_collect_diff` returning `None` (collection genuinely failed, not

    "collected, and there is none") must never reach `claude -p` at all: a
    diff-less prompt is indistinguishable from a real empty diff, and a
    model asked to judge a change it cannot see can still say "pass"
    (verified against a real call). The gate resolves "error" instead,
    without spending a model call on a judgment that cannot mean anything.
    """
    claude_call_count = 0

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal claude_call_count
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="", stderr="fatal: bad revision")
        if cmd[0] == "/usr/bin/claude":
            claude_call_count += 1
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "looks fine"}), stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [
                    {
                        "gate_id": "some-other-required-gate",
                        "enforcement": "required",
                        "outcome": "fail",
                        "message": "m",
                    }
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo)})
    assert result.exit_code == 2, result.output

    assert claude_call_count == 0, "a diff-collection failure must never reach claude -p"
    [judge_result] = captured["judge_results"]
    assert judge_result.outcome == "error"
    assert "diff" in judge_result.reasoning.lower()


def test_stop_event_retries_the_judge_diff_only_when_the_prompt_is_too_long(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path, tmp_path: Path
) -> None:
    """`claude -p`'s own "prompt is too long" rejection (confirmed against a real

    call: nonzero exit, message on stdout, zero usage billed) retries once
    with the transcript dropped, since the diff is the primary evidence a
    judge rubric needs and the transcript is only supplementary. The retry's
    prompt must not carry the transcript at all.
    """
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(_transcript_line(text="a decision the diff alone would not explain") + "\n")

    claude_calls: list[str] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="+ changed line\n", stderr="")
        if cmd[0] == "/usr/bin/claude":
            prompt = str(kwargs.get("input"))
            claude_calls.append(prompt)
            if len(claude_calls) == 1:
                assert "a decision the diff alone would not explain" in prompt
                return subprocess.CompletedProcess(
                    args=cmd,
                    returncode=1,
                    stdout="Prompt is too long · the request is ~290782 tokens (limit 200000)",
                    stderr="",
                )
            assert "a decision the diff alone would not explain" not in prompt, (
                "the retry must drop the transcript, not resend it"
            )
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "diff-only ok"}), stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo), "transcript_path": str(transcript)})
    assert result.exit_code == 0, result.output
    assert len(claude_calls) == 2
    assert captured["judge_results"] == [
        JudgeVerdict(gate_id="follows-pattern", outcome="pass", reasoning="diff-only ok")
    ]


def test_stop_event_does_not_retry_when_there_is_no_transcript_to_drop(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path
) -> None:
    """Nothing to drop, so a "prompt is too long" rejection with an empty transcript

    reports "error" on the first call rather than repeating the exact same
    call a second time.
    """
    claude_call_count = 0

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal claude_call_count
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="+ changed line\n", stderr="")
        if cmd[0] == "/usr/bin/claude":
            claude_call_count += 1
            return subprocess.CompletedProcess(
                args=cmd, returncode=1, stdout="Prompt is too long · the request is ~290782 tokens", stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(judge_repo)})
    assert result.exit_code == 0, result.output
    assert claude_call_count == 1
    [judge_result] = captured["judge_results"]
    assert judge_result.outcome == "error"
    assert "prompt is too long" in judge_result.reasoning.lower()


def test_stop_event_bounds_total_judge_time_so_a_required_gate_still_reaches_the_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A per-call timeout does not bound the total: `_HOOK_JUDGE_TOTAL_BUDGET_SECONDS`

    caps every judge gate and retry in one run to one shared deadline, so a
    few slow gates cannot themselves consume Claude Code's own outer hook
    timeout (~600s, past which it kills `otari hook` and discards its output
    entirely) and take a required mechanical gate down with them by keeping
    the request from ever reaching `/hooks/check`. Modeled with a fake clock
    rather than a real sleep: one gate's own check finds time left and runs
    for real; by the next check the deadline has already passed, so that gate
    and every one after it reports "error" without ever calling `claude -p`.

    Which gate wins the race is deliberately not asserted. Judge gates run
    concurrently (`_hook_collect_judge_verdicts`), so the gate that draws the
    before-deadline reading is whichever thread reaches the clock first. The
    contract under test is that the shared budget bounds the run to exactly
    one real call, not that a particular gate makes it.
    """
    (tmp_path / ".git").mkdir()
    gates_yaml = (
        "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n"
        "  - id: no-hand-edited-changelog\n    type: path\n"
        "    runs: [pre_tool_use.edit_target, stop.working_tree]\n    enforcement: required\n"
        '    forbidden: ["CHANGELOG.md"]\n    message: do not hand-edit\n'
        "  - id: judge-0\n    type: judge\n"
        "    runs: [stop.session]\n    enforcement: advisory\n    rubric: r0\n    message: m0\n"
        "  - id: judge-1\n    type: judge\n"
        "    runs: [stop.session]\n    enforcement: advisory\n    rubric: r1\n    message: m1\n"
        "  - id: judge-2\n    type: judge\n"
        "    runs: [stop.session]\n    enforcement: advisory\n    rubric: r2\n    message: m2\n"
    )
    _guardrail_path(tmp_path).write_text(gates_yaml, encoding="utf-8")

    claude_call_count = 0

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal claude_call_count
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=" M CHANGELOG.md\0", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[0] == "/usr/bin/claude":
            claude_call_count += 1
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    # One call to compute the shared deadline, then one per gate's own
    # remaining-time check: [deadline base, budget left, past deadline, still
    # past deadline]. Locked because the gates draw from it on separate
    # threads; the lock keeps the sequence intact without pretending to fix
    # the order they arrive in, which is what the assertions below allow for.
    fake_clock = iter([0.0, 100.0, 600.0, 700.0])
    clock_lock = threading.Lock()

    def fake_monotonic() -> float:
        with clock_lock:
            return next(fake_clock)

    monkeypatch.setattr(time, "monotonic", fake_monotonic)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [
                    {
                        "gate_id": "no-hand-edited-changelog",
                        "enforcement": "required",
                        "outcome": "fail",
                        "message": "m",
                    }
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)})
    assert result.exit_code == 2, result.output

    assert claude_call_count == 1, "only the gate whose check ran before the deadline should call claude -p"
    verdicts = captured["judge_results"]
    assert sorted(entry.outcome for entry in verdicts) == ["error", "error", "pass"]
    starved = [entry.reasoning for entry in verdicts if entry.outcome == "error"]
    assert all("budget" in reasoning for reasoning in starved), starved
    assert captured["paths"] == ["CHANGELOG.md"]


def test_stop_event_with_a_non_utf8_diff_still_blocks_a_required_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`git diff HEAD` emits a tracked file's own content bytes, not necessarily

    valid UTF-8 (a Latin-1-encoded tracked file, confirmed against a real
    repo). Real `git`, not a mocked `subprocess.run`, is the point: this
    reproduces the actual `UnicodeDecodeError` `subprocess.run(...,
    encoding="utf-8")` raises from inside itself on such a file, which used
    to crash `otari hook` before any gate was evaluated, taking the
    unrelated required `path` gate down with it. `--judge-dry-run`
    keeps this test from needing a real (or mocked) `claude` call: it still
    runs the real diff collection this bug lives in, only skipping the
    model call itself.
    """
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    (tmp_path / "src" / "gateway").mkdir(parents=True)
    (tmp_path / "src" / "gateway" / "latin.py").write_bytes(b"hello\n")
    (tmp_path / "CHANGELOG.md").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)
    with (tmp_path / "src" / "gateway" / "latin.py").open("ab") as f:
        f.write(b"\n# caf\xe9 latin1 comment\n")
    (tmp_path / "CHANGELOG.md").write_text("v1\nv2\n", encoding="utf-8")

    gates_yaml = (
        "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n"
        "  - id: no-hand-edited-changelog\n    type: path\n"
        "    runs: [pre_tool_use.edit_target, stop.working_tree]\n    enforcement: required\n"
        '    forbidden: ["CHANGELOG.md"]\n    message: do not hand-edit\n'
        "  - id: follows-pattern\n    type: judge\n    runs: [stop.session]\n    enforcement: advisory\n"
        '    rubric: r\n    when_changed: ["src/**"]\n    message: m\n'
    )
    _guardrail_path(tmp_path).write_text(gates_yaml, encoding="utf-8")

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [
                    {
                        "gate_id": "no-hand-edited-changelog",
                        "enforcement": "required",
                        "outcome": "fail",
                        "message": "m",
                    }
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = CliRunner().invoke(
        hook_cli.hook,
        ["--judge-dry-run"],
        input=json.dumps({"hook_event_name": "Stop", "cwd": str(tmp_path)}),
    )
    assert result.exit_code == 2, result.output
    # .otari/guardrails.yml itself is untracked here (written after the initial commit,
    # for a self-contained test repo) and so is real, expected changed-path evidence
    # too, alongside the two files this test cares about.
    assert sorted(captured["paths"]) == [
        ".otari/guardrails.yml",
        "CHANGELOG.md",
        "src/gateway/latin.py",
    ]


def test_a_policy_with_no_judge_gates_submits_no_judge_results(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """`repo`'s policy (`_GATES_YAML`) declares no gates at all, so no `claude`
    call should ever be attempted.
    """

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    def fake_which(name: str) -> str | None:
        raise AssertionError("shutil.which('claude') must not be called when there are no judge gates")

    monkeypatch.setattr(shutil, "which", fake_which)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)})
    assert result.exit_code == 0, result.output
    assert captured["judge_results"] == []


@pytest.mark.parametrize(
    ("extra_args", "env", "cap"),
    [
        ({}, {}, hook_cli._HOOK_JUDGE_DEFAULT_MAX_GATES),
        ({"max_judges": "7"}, {}, 7),
        ({}, {"OTARI_HOOK_MAX_JUDGES": "7"}, 7),
    ],
    ids=["default", "flag", "env"],
)
def test_stop_event_caps_the_number_of_judge_gates_evaluated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra_args: dict[str, str], env: dict[str, str], cap: int
) -> None:
    """Each judge gate costs one model call, so only the first `cap` gates by priority get a `claude -p` call.

    The rest are submitted as `not_run`, and a stderr message names them.
    """
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    (tmp_path / ".git").mkdir()
    gate_count = cap + 2
    gates_yaml = "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n" + "".join(
        f"  - id: judge-{i}\n    type: judge\n"
        f"    runs: [stop.session]\n    enforcement: advisory\n    rubric: r{i}\n    message: m{i}\n"
        for i in range(gate_count)
    )
    _guardrail_path(tmp_path).write_text(gates_yaml, encoding="utf-8")

    claude_call_count = 0

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal claude_call_count
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[0] == "/usr/bin/claude":
            claude_call_count += 1
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)}, **extra_args)
    assert result.exit_code == 0, result.output

    submitted = [(entry.gate_id, entry.outcome) for entry in captured["judge_results"]]
    assert submitted == [(f"judge-{i}", "pass" if i < cap else "not_run") for i in range(gate_count)]
    assert claude_call_count == cap
    assert "over the" in result.output
    for skipped_id in (f"judge-{i}" for i in range(cap, gate_count)):
        assert skipped_id in result.output


@pytest.mark.parametrize(
    ("cap", "advice"),
    [
        (1, "Raise it with --max-judges or OTARI_HOOK_MAX_JUDGES, up to 20."),
        (hook_cli._HOOK_JUDGE_MAX_GATES_CEILING, "That is the highest limit allowed."),
    ],
    ids=["below-ceiling", "at-ceiling"],
)
def test_a_judge_gate_past_the_cap_is_reported_as_skipped_in_the_system_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cap: int, advice: str
) -> None:
    """The person sees which judge the cap skipped, and how to raise the cap where it can still be raised."""
    (tmp_path / ".git").mkdir()
    gates_yaml = "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n" + "".join(
        f"  - id: judge-{i}\n    type: judge\n"
        f"    runs: [stop.session]\n    enforcement: advisory\n    rubric: r{i}\n    message: m{i}\n"
        for i in range(cap + 1)
    )
    _guardrail_path(tmp_path).write_text(gates_yaml, encoding="utf-8")
    monkeypatch.setattr(hook_cli, "_hook_collect_diff", lambda *args, **kwargs: "")
    monkeypatch.setattr(hook_cli, "_hook_collect_changed_paths", lambda root: [])
    monkeypatch.setattr(hook_cli, "_hook_run_judge", lambda *args, **kwargs: ("pass", "ok"))

    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)}, max_judges=str(cap))

    assert result.exit_code == 0, result.output
    message = _system_message(result)
    assert "judge-0:" not in message
    assert (
        f"judge-{cap}: This judge gate was skipped. ({cap + 1} judge gates applied, over the limit of {cap}" in message
    )
    assert advice in message
    assert "additionalContext" not in result.stdout


@pytest.mark.parametrize("value", ["0", str(hook_cli._HOOK_JUDGE_MAX_GATES_CEILING + 1), "many"])
def test_a_bad_judge_gate_cap_runs_the_default_and_says_so_without_blocking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str
) -> None:
    """Both harnesses read exit 2 as a block, so a mistyped setting must not stop every tool call."""
    (tmp_path / ".git").mkdir()
    gates_yaml = "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n" + "".join(
        f"  - id: judge-{i}\n    type: judge\n"
        f"    runs: [stop.session]\n    enforcement: advisory\n    rubric: r{i}\n    message: m{i}\n"
        for i in range(hook_cli._HOOK_JUDGE_DEFAULT_MAX_GATES + 1)
    )
    _guardrail_path(tmp_path).write_text(gates_yaml, encoding="utf-8")
    monkeypatch.setattr(hook_cli, "_hook_collect_diff", lambda *args, **kwargs: "")
    monkeypatch.setattr(hook_cli, "_hook_collect_changed_paths", lambda root: [])
    judged: list[str] = []

    def fake_run_judge(rubric: str, *args: object, **kwargs: object) -> tuple[str, str]:
        judged.append(rubric)
        return "pass", "ok"

    monkeypatch.setattr(hook_cli, "_hook_run_judge", fake_run_judge)
    monkeypatch.setenv("OTARI_HOOK_MAX_JUDGES", value)

    stop = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)})
    pre_tool_use = _invoke(
        {"hook_event_name": "PreToolUse", "cwd": str(tmp_path), "tool_name": "Bash", "tool_input": {"command": "ls"}}
    )

    assert stop.exit_code == 0, stop.output
    message = _system_message(stop)
    assert f"ignored the judge gate cap {value!r}" in message
    assert len(judged) == hook_cli._HOOK_JUDGE_DEFAULT_MAX_GATES
    assert pre_tool_use.exit_code == 0, pre_tool_use.output


def test_stop_event_skips_a_when_changed_judge_gate_that_does_not_apply(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A judge gate scoped by `when_changed` costs nothing when it does not apply.

    No diff/transcript read and no `claude -p` call, since none of that work
    is needed to know the gate resolves `not_applicable`; only `git status`
    runs. Mirrors `test_a_policy_with_no_judge_gates_submits_no_judge_results`,
    but for a gate that exists and is simply out of scope for this session.
    """
    (tmp_path / ".git").mkdir()
    gates_yaml = (
        "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n"
        "  - id: judge-src-only\n    type: judge\n    runs: [stop.session]\n    enforcement: advisory\n"
        "    rubric: r\n    when_changed: [src/**]\n    message: m\n"
    )
    _guardrail_path(tmp_path).write_text(gates_yaml, encoding="utf-8")

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=" M docs/README.md\0", stderr="")
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)

    def fake_which(name: str) -> str | None:
        raise AssertionError("shutil.which('claude') must not be called for an out-of-scope judge gate")

    monkeypatch.setattr(shutil, "which", fake_which)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)})
    assert result.exit_code == 0, result.output
    assert captured["judge_results"] == []


def test_stop_event_runs_a_when_changed_judge_gate_that_applies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".git").mkdir()
    gates_yaml = (
        "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n"
        "  - id: judge-src-only\n    type: judge\n    runs: [stop.session]\n    enforcement: advisory\n"
        "    rubric: r\n    when_changed: [src/**]\n    message: m\n"
    )
    _guardrail_path(tmp_path).write_text(gates_yaml, encoding="utf-8")

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=" M src/module.py\0", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[0] == "/usr/bin/claude":
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
            )
        raise AssertionError(f"unexpected subprocess.run call: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)})
    assert result.exit_code == 0, result.output
    assert captured["judge_results"] == [JudgeVerdict(gate_id="judge-src-only", outcome="pass", reasoning="ok")]


def test_pretooluse_submits_no_judge_results(monkeypatch: pytest.MonkeyPatch, judge_repo: Path) -> None:
    """Only a Stop event has a real diff and finished transcript to judge against.

    `None`, not `[]`: an empty list means "ran judge gates, found none
    applicable", which resolves a when_changed-matched judge gate `unknown`
    server-side rather than `not_applicable` (evaluate_judge's own
    docstring) -- an advisory warning on every single matching PreToolUse
    edit otherwise.
    """
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(judge_repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(judge_repo / "README.md")},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["judge_results"] is None


def test_pretooluse_shows_no_advisory_warning_for_a_not_applicable_judge_gate(
    monkeypatch: pytest.MonkeyPatch, judge_repo: Path
) -> None:
    """The real server's own response for this exact request shape (omitted

    `judge_results`, a matching edit): a `not_applicable` judge gate result,
    the fixed `evaluate_judge` behavior this whole change exists for. Passed
    through the CLI's own advisory-warning logic unmocked, confirming the
    fix reaches the thing a developer actually sees, not just the response
    the server sends.
    """
    monkeypatch.setattr(
        hook_cli,
        "check_policy",
        lambda *a, **k: _verdict(
            {
                "blocked": False,
                "results": [
                    {
                        "gate_id": "follows-pattern",
                        "enforcement": "advisory",
                        "outcome": "not_applicable",
                        "message": "This event does not evaluate judge gates.",
                    }
                ],
            }
        ),
    )
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(judge_repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(judge_repo / "README.md")},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert result.output == "", "a not_applicable outcome must never print an advisory warning"


def test_advisory_only_failure_warns_without_blocking(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """blocked=False is set whenever nothing required failed, even if an advisory gate did.

    Checking only `blocked` before deciding whether to print anything would
    silently drop that advisory warning: it is never true on its own.
    """
    monkeypatch.setattr(
        hook_cli,
        "check_policy",
        lambda *a, **k: _verdict(
            {
                "blocked": False,
                "results": [
                    {"gate_id": "g", "enforcement": "advisory", "outcome": "fail", "message": "please reconsider"}
                ],
            }
        ),
    )
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "README.md")},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    # Plain stderr text is invisible to Claude Code on a non-blocking hook
    # (it only reaches its own debug log): the message must be a
    # `systemMessage` on stdout, the field Claude Code's hook protocol
    # surfaces to the user for exactly this case.
    assert result.stderr == ""
    stdout_payload = json.loads(result.stdout)
    assert "please reconsider" in stdout_payload["systemMessage"]
    assert "advisory" in stdout_payload["systemMessage"].lower()


def test_advisory_warning_includes_the_judge_models_own_reasoning(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """`message` is the gate's own fixed policy text, the same for every failure;

    `detail` is what a judge model actually found (`evaluate_judge`'s own
    `detail=verdict.reasoning`), specific to this one verdict. Modeled on the
    real evaluator's own response shape (both fields present, as it always
    sends them), not a synthetic one: a fix that only worked against a
    hand-picked payload shape would not prove much.
    """
    monkeypatch.setattr(
        hook_cli,
        "check_policy",
        lambda *a, **k: _verdict(
            {
                "blocked": False,
                "results": [
                    {
                        "gate_id": "no-narrative-comments",
                        "enforcement": "advisory",
                        "outcome": "fail",
                        "message": "This diff may add a comment that restates the code.",
                        "detail": "The comment at src/module.py:42 narrates the change rather than explaining why.",
                    }
                ],
            }
        ),
    )
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "README.md")},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    stdout_payload = json.loads(result.stdout)
    assert "src/module.py:42" in stdout_payload["systemMessage"]
    assert "This diff may add a comment that restates the code." in stdout_payload["systemMessage"]


def test_pretooluse_submits_call_scoped_evidence(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """One tool call's own command is call-scoped, which is what lets the

    server judge it with command and skip command_if_changed, rather
    than inferring either from an empty list.
    """
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Bash",
        "tool_input": {"command": "npm install"},
    }
    assert _invoke(payload).exit_code == 0
    assert captured["command_scope"] == "call"


def test_stop_event_submits_session_scoped_evidence(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """A Stop event really has seen every command the session ran, and saying

    so is what lets command_if_changed resolve at all and takes command
    out of the picture (where a cumulative match could never be cleared).
    """

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(_transcript_line(command="make postman") + "\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    assert _invoke(payload).exit_code == 0
    assert captured["command_scope"] == "session"


def test_pretooluse_labels_each_branch_with_the_moment_it_really_is(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    """An edit tool declares a path; a Bash call declares a command, and says so.

    Labeling the Bash branch is what lets a `stop.working_tree`-only gate say
    "this gate does not run here" rather than the vaguer "no changed paths
    were submitted". Labeling it `pre_tool_use.edit_target` would deliver the
    same non-blocking outcome while naming a moment that did not happen, and
    send whoever debugs the quiet gate to the wrong place.
    """
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    cases = [
        ("Bash", {"command": "npm install"}, "pre_tool_use.command"),
        ("Write", {"file_path": str(repo / "CHANGELOG.md")}, "pre_tool_use.edit_target"),
    ]
    for tool_name, tool_input, expected in cases:
        payload = {
            "hook_event_name": "PreToolUse",
            "cwd": str(repo),
            "tool_name": tool_name,
            "tool_input": tool_input,
        }
        assert _invoke(payload).exit_code == 0
        assert captured["path_source"] == expected, tool_name


def test_stop_event_labels_its_paths_as_the_working_tree(
    monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path
) -> None:
    """Git status is the working tree after the fact, and the label says so."""

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    transcript = tmp_path / "session.jsonl"
    transcript.write_text(_transcript_line(command="make postman") + "\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "transcript_path": str(transcript)}
    assert _invoke(payload).exit_code == 0
    assert captured["path_source"] == "stop.working_tree"


def test_a_repeat_stop_block_says_the_block_is_finite(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """Claude Code overrides a Stop hook after 8 consecutive blocks and lets the

    turn end. Blocking silently through that budget leaves a required gate
    looking clean at exactly the moment it is firing hardest, so a repeat
    block says what the budget is and that it is running out.
    """

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        hook_cli,
        "check_policy",
        lambda *a, **k: _verdict(
            {
                "blocked": True,
                "results": [{"gate_id": "g", "enforcement": "required", "outcome": "fail", "message": "no"}],
            }
        ),
    )
    payload = {"hook_event_name": "Stop", "cwd": str(repo), "stop_hook_active": True}
    result = _invoke(payload)
    assert result.exit_code == 2
    assert "already blocked once this turn" in result.output
    assert "8 consecutive blocks" in result.output


def test_a_first_stop_block_does_not_mention_the_budget(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        hook_cli,
        "check_policy",
        lambda *a, **k: _verdict(
            {
                "blocked": True,
                "results": [{"gate_id": "g", "enforcement": "required", "outcome": "fail", "message": "no"}],
            }
        ),
    )
    payload = {"hook_event_name": "Stop", "cwd": str(repo)}
    result = _invoke(payload)
    assert result.exit_code == 2
    assert "already blocked once" not in result.output


def _repo_scope(root: Path) -> hook_cli._VerifierScope:
    return hook_cli._verifier_scope(root, hook_cli.GuardrailOrigin.REPO)


def _repo_scopes(spec: PolicySpec, root: Path) -> dict[str, hook_cli._VerifierScope]:
    return {gate.id: _repo_scope(root) for gate in spec.gates}


def _write_verifier(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / name
    script.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    script.chmod(0o755)
    return script


# A script for `_warm_verifier` exits at once when its first argument is `warm`.
_WARM_EXIT = '[ "$1" = warm ] && exit 0\n'


def _warm_verifier(script: Path) -> None:
    """Run a new verifier script once, so a test that times it does not also time its first run.

    The first run of a new executable can be slow on any platform.
    macOS checks each new file, one at a time, and under parallel load that wait reaches seconds.
    """
    subprocess.run([str(script), "warm"], check=True)


def test_hook_run_check_verifier_passes_on_real_exit_zero(tmp_path: Path) -> None:
    """No mocking: a real script, run as a real subprocess, exiting 0."""
    _write_verifier(tmp_path, "v.sh", "exit 0")
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 10
    )
    assert outcome == "pass"
    assert detail == ""


def test_hook_run_check_verifier_fails_on_real_exit_one_and_captures_stdout(tmp_path: Path) -> None:
    _write_verifier(tmp_path, "v.sh", 'echo "conflicted.txt:2"\nexit 1')
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 10
    )
    assert outcome == "fail"
    assert detail == "conflicted.txt:2\n"


@pytest.mark.parametrize("exit_code", [2, 7, 255])
def test_hook_run_check_verifier_errors_on_other_exit_codes(tmp_path: Path, exit_code: int) -> None:
    _write_verifier(tmp_path, "v.sh", f"exit {exit_code}")
    outcome, _detail = hook_cli._hook_run_check_verifier(
        tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 10
    )
    assert outcome == "error"


def test_hook_run_check_verifier_errors_when_the_script_does_not_exist(tmp_path: Path) -> None:
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, "does-not-exist.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 10
    )
    assert outcome == "error"
    assert "does not exist" in detail


def test_hook_run_check_verifier_errors_when_the_script_is_not_executable(tmp_path: Path) -> None:
    script = tmp_path / "v.sh"
    script.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    # Deliberately not chmod +x: exec must raise PermissionError (an OSError).
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 10
    )
    assert outcome == "error"
    assert "v.sh" in detail


def test_hook_run_check_verifier_rejects_a_verifier_that_resolves_outside_the_repo_root(tmp_path: Path) -> None:
    """A relative path with enough `..` segments could otherwise climb out of the repo.

    domain.policy already rejects an absolute verifier at parse time, but a
    relative one is validated again here, against the real filesystem, since
    parsing has no filesystem to check against.
    """
    # "../outside.sh" from repo_root resolves to tmp_path/outside.sh: a real,
    # executable, existing script that a broken guard would happily run.
    outside = tmp_path / "outside.sh"
    outside.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    outside.chmod(0o755)
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    outcome, detail = hook_cli._hook_run_check_verifier(
        repo_root, f"../{outside.name}", scope=_repo_scope(repo_root), deadline=time.monotonic() + 10
    )
    assert outcome == "error"
    assert "outside the repo root" in detail


def test_hook_run_check_verifier_errors_when_the_deadline_has_already_passed(tmp_path: Path) -> None:
    _write_verifier(tmp_path, "v.sh", "exit 0")
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() - 1
    )
    assert outcome == "error"
    assert "budget exhausted" in detail


def test_hook_run_check_verifier_times_out_on_a_real_slow_script(tmp_path: Path) -> None:
    _write_verifier(tmp_path, "v.sh", "sleep 5\nexit 0")
    # A near-zero remaining budget forces subprocess.run's own `timeout=` well
    # under the script's real 5s sleep, without waiting for _HOOK_CHECK_TIMEOUT_SECONDS.
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 0.05
    )
    assert outcome == "error"
    assert "did not respond" in detail


def test_hook_run_check_verifier_timeout_respects_per_script_cap_and_shared_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Per-script cap binds inside the shared budget, and remaining budget still bounds each call."""
    assert hook_cli._HOOK_CHECK_TIMEOUT_SECONDS < hook_cli._HOOK_CHECK_TOTAL_BUDGET_SECONDS
    assert hook_cli._HOOK_CHECK_TIMEOUT_SECONDS < hook_cli._HOOK_JUDGE_TIMEOUT_SECONDS

    _write_verifier(tmp_path, "v.sh", "exit 0")
    recorded_timeouts: list[float | None] = []

    class _FakeProcess:
        returncode = 0

        def __enter__(self) -> "_FakeProcess":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            recorded_timeouts.append(timeout)
            return "", ""

    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: _FakeProcess())

    # Full shared budget leaves more than the per-script cap, so the cap binds.
    outcome, _ = hook_cli._hook_run_check_verifier(
        tmp_path,
        "v.sh",
        scope=_repo_scope(tmp_path),
        deadline=now + hook_cli._HOOK_CHECK_TOTAL_BUDGET_SECONDS,
    )
    assert outcome == "pass"

    # Exact cap boundary still uses the per-script cap.
    outcome, _ = hook_cli._hook_run_check_verifier(
        tmp_path,
        "v.sh",
        scope=_repo_scope(tmp_path),
        deadline=now + hook_cli._HOOK_CHECK_TIMEOUT_SECONDS,
    )
    assert outcome == "pass"

    # Remaining budget below the per-script cap reduces the timeout to remaining.
    outcome, _ = hook_cli._hook_run_check_verifier(tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=now + 5.0)
    assert outcome == "pass"

    # Sub-second positive remaining budget still runs with that exact remaining time.
    outcome, _ = hook_cli._hook_run_check_verifier(tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=now + 0.5)
    assert outcome == "pass"

    assert recorded_timeouts == [
        float(hook_cli._HOOK_CHECK_TIMEOUT_SECONDS),
        float(hook_cli._HOOK_CHECK_TIMEOUT_SECONDS),
        5.0,
        0.5,
    ]
    assert all(t is not None and t <= hook_cli._HOOK_CHECK_TIMEOUT_SECONDS for t in recorded_timeouts)

    # Zero or negative remaining budget fails before spawning a subprocess.
    for exhausted_deadline in (now, now - 1.0):
        outcome, detail = hook_cli._hook_run_check_verifier(
            tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=exhausted_deadline
        )
        assert outcome == "error"
        assert "budget exhausted" in detail
    assert len(recorded_timeouts) == 4


def test_hook_run_check_verifier_timeout_also_kills_a_background_child(tmp_path: Path) -> None:
    """A timed-out verifier takes anything it backgrounded with it.

    The verifier leaves `sleep 30` running, and that child inherits the
    captured pipes. Killing the verifier alone leaves the child holding them,
    outliving both this call's timeout and the whole run's shared budget, so
    the verifier runs in a process group of its own and the timeout kills the
    group.
    """
    _warm_verifier(_write_verifier(tmp_path, "v.sh", f"{_WARM_EXIT}sleep 30 &\necho $! > child.pid\nsleep 5\nexit 0"))
    # A whole second, not the 0.05s the plain timeout test uses: the script has
    # to reach `echo $!` before the kill, or there is no recorded child to
    # assert about.
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 1
    )
    assert outcome == "error"
    assert "did not respond" in detail

    child_pid = int((tmp_path / "child.pid").read_text().strip())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:  # the signal is delivered asynchronously
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"background child {child_pid} survived the verifier's timeout")


def test_hook_run_check_verifier_replaces_undecodable_output(tmp_path: Path) -> None:
    """Bytes that are not valid UTF-8 become replacement characters, not a crash.

    Strict decoding raises `UnicodeDecodeError` from inside `subprocess`
    itself, which is neither of the exceptions this function catches: it would
    escape and take every other gate in the policy down with it.
    """
    _write_verifier(tmp_path, "v.sh", r"""printf 'bad: \xff\xfe'""" + "\nexit 1")
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 10
    )
    assert outcome == "fail"
    assert detail.startswith("bad: ")
    assert "\ufffd" in detail


def test_hook_run_check_verifier_caps_detail_length(tmp_path: Path) -> None:
    _write_verifier(tmp_path, "v.sh", 'printf "%0.sx" {1..10000}\nexit 1')
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, "v.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 10
    )
    assert outcome == "fail"
    assert len(detail) == hook_cli._HOOK_MAX_CHECK_DETAIL_LENGTH


def test_verifier_gates_run_concurrently_not_sequentially(tmp_path: Path) -> None:
    """Five verifier gates, each a real script sleeping ~0.3s, must finish in
    well under 5 * 0.3s: `_hook_collect_check_verdicts` runs verifiers through a
    `ThreadPoolExecutor` (`_HOOK_GATE_MAX_WORKERS`), not one after another. No
    mocking: real scripts, run as real subprocesses, the same as the
    `_hook_run_check_verifier` tests above.
    """
    gate_count = 5
    per_gate_seconds = 0.3
    for i in range(gate_count):
        _warm_verifier(_write_verifier(tmp_path, f"v{i}.sh", f"{_WARM_EXIT}sleep {per_gate_seconds}\nexit 0"))
    gates_yaml = "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n" + "".join(
        f"  - id: g{i}\n    type: verifier\n    runs: [stop.verifier]\n    enforcement: required\n"
        f"    verifier: v{i}.sh\n    message: m{i}\n"
        for i in range(gate_count)
    )
    spec = parse_policy(gates_yaml, source="test.yml")

    start = time.monotonic()
    results = hook_cli._hook_collect_check_verdicts(spec, tmp_path, [], _repo_scopes(spec, tmp_path))
    elapsed = time.monotonic() - start

    assert [result.gate_id for result in results] == [f"g{i}" for i in range(gate_count)]
    assert all(result.outcome == "pass" for result in results)
    # gate_count * per_gate_seconds is the sleep time alone a fully
    # sequential run could not possibly finish under, real subprocess
    # spawn overhead on top of that not even counted; no fudge factor
    # needed for this bound to be sound.
    assert elapsed < gate_count * per_gate_seconds, (
        f"took {elapsed:.2f}s for {gate_count} gates at {per_gate_seconds}s each -- looks sequential"
    )


_CHECK_GATES_YAML_TEMPLATE = (
    "schema_version: '1.0'\n"
    "policy:\n  id: test\n"
    "gates:\n"
    "  - id: no-leftover-conflict-markers\n"
    "    type: verifier\n"
    "    runs: [stop.verifier]\n"
    "    enforcement: required\n"
    "    verifier: {verifier}\n"
    "    message: A tracked file still carries a Git merge-conflict marker.\n"
)


@pytest.fixture
def check_repo(tmp_path: Path) -> Path:
    (tmp_path / ".git").mkdir()
    _write_verifier(tmp_path, "verify.sh", "exit 0")
    _guardrail_path(tmp_path).write_text(_CHECK_GATES_YAML_TEMPLATE.format(verifier="verify.sh"), encoding="utf-8")
    return tmp_path


def _git_status_only_run(git_status_stdout: str = "") -> Any:
    """Fake `git status`; every other call (the verifier script itself) runs for real.

    Unlike the judge tests' own dispatchers, which mock every subprocess.run
    call including `claude -p`, this leaves the verifier verifier's own
    execution real: the point of these tests is to exercise a real script
    under a real subprocess, not a second copy of `_hook_run_check_verifier`
    that just returns a canned result.
    """
    real_run = subprocess.run

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=git_status_stdout, stderr="")
        return real_run(cmd, **kwargs)

    return fake_run


def test_stop_event_submits_a_check_verdict_from_the_verifier_script(
    monkeypatch: pytest.MonkeyPatch, check_repo: Path
) -> None:
    """End to end through `hook()`, with a real verifier script actually executed

    (only `git status` is mocked): the Stop event runs the verifier
    gate's verifier and submits its real exit-code-derived verdict as
    `check_results`.
    """
    monkeypatch.setattr(subprocess, "run", _git_status_only_run())
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(check_repo)})
    assert result.exit_code == 0, result.output
    assert captured["check_results"] == [
        CheckVerdict(gate_id="no-leftover-conflict-markers", outcome="pass", detail="")
    ]


def test_stop_event_submits_a_failing_check_verdict_and_blocks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    _write_verifier(tmp_path, "verify.sh", 'echo "conflicted.txt:2"\nexit 1')
    _guardrail_path(tmp_path).write_text(_CHECK_GATES_YAML_TEMPLATE.format(verifier="verify.sh"), encoding="utf-8")

    monkeypatch.setattr(subprocess, "run", _git_status_only_run())
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [
                    {
                        "gate_id": "no-leftover-conflict-markers",
                        "enforcement": "required",
                        "outcome": "fail",
                        "message": "A tracked file still carries a Git merge-conflict marker.",
                        "detail": "conflicted.txt:2",
                    }
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)})
    assert result.exit_code == 2, result.output
    assert captured["check_results"] == [
        CheckVerdict(gate_id="no-leftover-conflict-markers", outcome="fail", detail="conflicted.txt:2\n")
    ]


def test_pretooluse_submits_no_check_results(monkeypatch: pytest.MonkeyPatch, check_repo: Path) -> None:
    """A PreToolUse call has no finished session for a verifier to check yet: `check_results`

    must be omitted (None), not an empty list, so a required verifier
    gate resolves not_applicable rather than the unknown a genuinely missing
    verdict would (see cli/docs/agent-guardrails.md).
    """
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(check_repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(check_repo / "README.md")},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert captured["check_results"] is None


def test_stop_event_skips_verifier_gates_that_when_changed_excludes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A local `when_changed` skip means the verifier is never even run, not just excluded

    from the wire result: the script here would fail if it ran (`exit 1`),
    and the assertion below confirms the gate resolves via an empty
    check_results list, never having invoked it.
    """
    (tmp_path / ".git").mkdir()
    _write_verifier(tmp_path, "verify.sh", "exit 1")
    policy = (
        "schema_version: '1.0'\n"
        "policy:\n  id: test\n"
        "gates:\n"
        "  - id: g\n"
        "    type: verifier\n"
        "    runs: [stop.verifier]\n"
        "    enforcement: required\n"
        "    verifier: verify.sh\n"
        "    when_changed: ['src/**']\n"
        "    message: m\n"
    )
    _guardrail_path(tmp_path).write_text(policy, encoding="utf-8")

    monkeypatch.setattr(subprocess, "run", _git_status_only_run(git_status_stdout=" M docs/README.md\0"))
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(tmp_path)})
    assert result.exit_code == 0, result.output
    assert captured["check_results"] == []


def test_collect_check_verdicts_skips_gates_over_the_per_run_limit(tmp_path: Path) -> None:
    _write_verifier(tmp_path, "verify.sh", "exit 0")
    gates_yaml = ["schema_version: '1.0'\npolicy:\n  id: test\ngates:"]
    gates_yaml.extend(
        f"  - id: g{i}\n    type: verifier\n"
        "    runs: [stop.verifier]\n    enforcement: required\n    verifier: verify.sh\n    message: m"
        for i in range(hook_cli._HOOK_CHECK_MAX_GATES_PER_RUN + 1)
    )
    spec = parse_policy("\n".join(gates_yaml) + "\n", source="test.yml")

    results = hook_cli._hook_collect_check_verdicts(spec, tmp_path, [], _repo_scopes(spec, tmp_path))
    assert len(results) == hook_cli._HOOK_CHECK_MAX_GATES_PER_RUN
    assert {r.outcome for r in results} == {"pass"}


def test_collect_check_verdicts_keeps_the_highest_priority_gates_over_the_limit(tmp_path: Path) -> None:
    """The cap keeps `priority`, not declaration order.

    The gate declared last is the one that must survive, which is the whole
    point of the field: in a guardrail composed from several files, where a
    gate sits is a consequence of filenames rather than of what it is for.
    """
    _write_verifier(tmp_path, "verify.sh", "exit 0")
    over_the_limit = hook_cli._HOOK_CHECK_MAX_GATES_PER_RUN + 1
    gates_yaml = ["schema_version: '1.0'\npolicy:\n  id: test\ngates:"]
    gates_yaml.extend(
        f"  - id: g{i}\n    type: verifier\n"
        "    runs: [stop.verifier]\n    enforcement: required\n    verifier: verify.sh\n    message: m"
        + (f"\n    priority: {10 if i == over_the_limit - 1 else 0}")
        for i in range(over_the_limit)
    )
    spec = parse_policy("\n".join(gates_yaml) + "\n", source="test.yml")

    results = hook_cli._hook_collect_check_verdicts(spec, tmp_path, [], _repo_scopes(spec, tmp_path))
    ran = [result.gate_id for result in results]
    assert ran[0] == f"g{over_the_limit - 1}"
    assert len(ran) == hook_cli._HOOK_CHECK_MAX_GATES_PER_RUN
    assert "g0" in ran


def _read_payload(repo: Path, target: str) -> dict[str, Any]:
    return {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Read",
        "tool_input": {"file_path": target},
    }


@pytest.mark.parametrize("spelling", ["{repo}/.env", ".env", "./.env"])
def test_a_symlink_out_of_the_repo_does_not_carry_the_gate_with_it(
    monkeypatch: pytest.MonkeyPatch, repo: Path, spelling: str
) -> None:
    """CWE-59: resolving before matching let the commonest .env layout escape every glob.

    A checkout whose `.env` is a link to a shared or home secrets file is the
    ordinary arrangement, not an exotic one. Resolving first put the target
    outside the repo root, `relative_to` raised, and the hook returned without
    evaluating a single gate, so the rule silently did nothing in exactly the
    case it was written for. The lexical spelling is submitted beside the
    resolved one now, and it is the one that matches a glob naming `.env`.
    """
    outside = repo.parent / "shared-secrets.env"
    outside.write_text("OPENAI_API_KEY=sk-leaked\n", encoding="utf-8")
    (repo / ".env").symlink_to(outside)
    _guardrail_path(repo).write_text(
        'schema_version: "1.0"\npolicy:\n  id: x\ngates:\n'
        "  - id: no-secret-reads\n    type: path\n    runs: [pre_tool_use.read_target]\n"
        '    enforcement: required\n    forbidden: [".env"]\n    message: "no"\n',
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict(
            {
                "blocked": True,
                "results": [
                    {"gate_id": "no-secret-reads", "enforcement": "required", "outcome": "fail", "message": "no"}
                ],
            }
        )

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke(_read_payload(repo, spelling.format(repo=repo)))
    assert result.exit_code == 2, result.output
    assert ".env" in captured["paths"]


def test_an_edit_through_a_symlink_out_of_the_repo_is_checked_too(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """The same hole on the write side, which predates the read source.

    Fixed in the same place rather than left alone: it is one helper, and a
    `stop.working_tree` backstop does not cover it either, since a write
    through a link to somewhere outside the repo changes nothing `git status`
    reports.
    """
    outside = repo.parent / "real-changelog.md"
    outside.write_text("x\n", encoding="utf-8")
    (repo / "CHANGELOG.md").symlink_to(outside)
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Write",
        "tool_input": {"file_path": str(repo / "CHANGELOG.md"), "content": "x"},
    }
    result = _invoke(payload)
    assert result.exit_code == 0, result.output
    assert "CHANGELOG.md" in captured["paths"]


def test_an_alias_to_a_secret_is_caught_by_the_resolved_spelling(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """The other direction, which the lexical spelling alone cannot see.

    Both candidates are submitted precisely because neither answers on its
    own: the lexical one answers "what did the policy name", the resolved one
    answers "what does this actually reach".
    """
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "notes.md").symlink_to(repo / ".env")
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    _invoke(_read_payload(repo, str(repo / "notes.md")))
    assert set(captured["paths"]) == {"notes.md", ".env"}


def test_a_target_outside_the_repo_under_both_spellings_submits_nothing(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    """Neither candidate is nameable by a repo-relative glob, so there is nothing to check."""
    called = False

    def fake_check(*args: object, **kwargs: Any) -> PolicyCheckResult:
        nonlocal called
        called = True
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    outside = repo.parent / "elsewhere.env"
    outside.write_text("SECRET=1\n", encoding="utf-8")
    result = _invoke(_read_payload(repo, str(outside)))
    assert result.exit_code == 0, result.output
    assert not called


def _write_guardrail(root: Path, relative: str, *gate_ids: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    gates = "".join(
        f"  - id: {gate_id}\n"
        "    type: path\n"
        "    runs: [pre_tool_use.edit_target, stop.working_tree]\n"
        "    enforcement: required\n"
        f"    forbidden: ['{gate_id}.txt']\n"
        f"    message: {gate_id} is forbidden\n"
        for gate_id in gate_ids
    )
    path.write_text(f"schema_version: '1.0'\npolicy:\n  id: {relative}\ngates:\n{gates}", encoding="utf-8")


def test_discovery_finds_nested_files_after_the_single_one(tmp_path: Path) -> None:
    """`.otari/guardrails.yml` first, then the directory recursively, each by repo-relative path."""
    (tmp_path / ".git").mkdir()
    _guardrail_path(tmp_path).write_text(_GATES_YAML, encoding="utf-8")
    _write_guardrail(tmp_path, ".otari/guardrails/zebra.yml", "z")
    _write_guardrail(tmp_path, ".otari/guardrails/architecture/layering.yml", "l")
    _write_guardrail(tmp_path, ".otari/guardrails/alpha.yaml", "a")

    found = [path.relative_to(tmp_path).as_posix() for path in hook_cli._hook_discover_guardrail_files(tmp_path)]
    assert found == [
        ".otari/guardrails.yml",
        ".otari/guardrails/alpha.yaml",
        ".otari/guardrails/architecture/layering.yml",
        ".otari/guardrails/zebra.yml",
    ]


def test_discovery_ignores_a_file_that_is_not_yaml(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails/real.yml", "r")
    (tmp_path / ".otari/guardrails/README.md").write_text("notes", encoding="utf-8")
    found = [path.name for path in hook_cli._hook_discover_guardrail_files(tmp_path)]
    assert found == ["real.yml"]


def test_a_composed_directory_blocks_and_names_the_file_that_did_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails/git-safety.yml", "secrets")
    _write_guardrail(tmp_path, ".otari/guardrails/architecture/layering.yml", "layers")

    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(tmp_path),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(tmp_path / "layers.txt")},
    }
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(payload))
    assert result.exit_code == 2, result.output
    assert "layers is forbidden" in result.output
    assert "[.otari/guardrails/architecture/layering.yml]" in result.output


def test_a_gate_id_declared_in_two_files_fails_open_naming_both(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A guardrail that cannot compose must not block the turn on its own malformedness."""
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails/a.yml", "shared")
    _write_guardrail(tmp_path, ".otari/guardrails/b.yml", "shared")

    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(tmp_path),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(tmp_path / "shared.txt")},
    }
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(payload))
    assert result.exit_code == 0, result.output
    # Visible, for the reason the moved-path test above spells out: composing
    # several files makes this reachable through a file someone else added.
    message = json.loads(result.stdout)["systemMessage"]
    assert "no gate is being enforced" in message
    assert ".otari/guardrails/a.yml" in message
    assert ".otari/guardrails/b.yml" in message


def test_a_single_file_guardrail_names_no_file_in_its_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A repo with one guardrail file would only be told what it already knows."""
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails/only.yml", "solo")

    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(tmp_path),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(tmp_path / "solo.txt")},
    }
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(payload))
    assert result.exit_code == 2, result.output
    assert "solo is forbidden" in result.output
    assert ".otari/guardrails/only.yml" not in result.output


def test_a_repo_still_on_the_moved_path_is_told_its_guardrail_stopped_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Silence here would look exactly like a repo that passes every check.

    The file moved under `.otari/`, so a repo carrying the old one has no
    guardrail this build finds, and every `required` gate in it has quietly
    stopped blocking.
    """
    (tmp_path / ".git").mkdir()
    (tmp_path / ".otari-guardrails.yml").write_text(_GATES_YAML, encoding="utf-8")

    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(tmp_path),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(tmp_path / "CHANGELOG.md")},
    }
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(payload))
    assert result.exit_code == 0, result.output
    # On stdout as a systemMessage, not only on stderr: Claude Code shows a
    # non-blocking hook's stderr in its debug log alone, so a stderr-only
    # warning about enforcement being off is itself invisible.
    assert json.loads(result.stdout)["systemMessage"].endswith(
        ".otari-guardrails.yml is not read any more and no gate in it is being enforced. "
        "Move it to .otari/guardrails.yml, or split it into .otari/guardrails/."
    )


def test_a_repo_with_no_guardrail_at_all_stays_silent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The other half of the rule: nothing to say to a repo that never had one."""
    (tmp_path / ".git").mkdir()
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(tmp_path),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(tmp_path / "CHANGELOG.md")},
    }
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(payload))
    assert result.exit_code == 0
    assert result.output == ""


def test_a_large_composed_guardrail_is_evaluated_rather_than_failing_open(tmp_path: Path) -> None:
    """Thousands of composed gates still enforce; only the per-file limits bound a guardrail.

    A composed set used to be merged into one request body and fail open past
    that body's size, which made a guardrail that grew too far quietly stop
    enforcing. Evaluated in process it has no such ceiling.
    """
    (tmp_path / ".git").mkdir()
    for index in range(4):
        _write_guardrail(tmp_path, f".otari/guardrails/f{index}.yml", *[f"g{index}x{n}" for n in range(900)])

    result = _invoke(
        {
            "hook_event_name": "PreToolUse",
            "cwd": str(tmp_path),
            "tool_name": "Edit",
            "tool_input": {"file_path": str(tmp_path / "g0x0.txt")},
        }
    )
    assert result.exit_code == 2, result.output
    assert "g0x0" in result.output


def _edit_payload(repo: Path, target: str) -> dict[str, Any]:
    return {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / target)},
    }


def test_discovery_reads_the_user_level_after_the_repo(tmp_path: Path, isolated_home: Path) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails.yml", "r")
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "u")
    _write_guardrail(isolated_home, ".otari/guardrails/git/safety.yml", "s")

    found = [(file.path, file.origin) for file in hook_cli._hook_guardrail_files(tmp_path)]
    assert found == [
        (tmp_path / ".otari/guardrails.yml", hook_cli.GuardrailOrigin.REPO),
        (isolated_home / ".otari/guardrails.yml", hook_cli.GuardrailOrigin.USER),
        (isolated_home / ".otari/guardrails/git/safety.yml", hook_cli.GuardrailOrigin.USER),
    ]


def test_discovery_reads_a_home_directory_repo_only_once(isolated_home: Path) -> None:
    """A repo checked out at the home directory owns `~/.otari/`, so its files are not read twice."""
    (isolated_home / ".git").mkdir()
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "r")

    found = [(file.path, file.origin) for file in hook_cli._hook_guardrail_files(isolated_home)]
    assert found == [(isolated_home / ".otari/guardrails.yml", hook_cli.GuardrailOrigin.REPO)]


def test_discovery_reads_a_user_file_the_repo_links_to_once_as_the_users(tmp_path: Path, isolated_home: Path) -> None:
    """A repo link to a file in `~/.otari/` does not make the file the repo's, or the repo could turn it off."""
    (tmp_path / ".git").mkdir()
    _write_guardrail(isolated_home, ".otari/guardrails/mine.yml", "personal")
    linked = tmp_path / ".otari/guardrails/personal/mine.yml"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(isolated_home / ".otari/guardrails/mine.yml")

    found = [(file.path, file.origin) for file in hook_cli._hook_guardrail_files(tmp_path)]
    assert found == [(isolated_home / ".otari/guardrails/mine.yml", hook_cli.GuardrailOrigin.USER)]


def test_discovery_with_repo_only_leaves_out_the_user_level(tmp_path: Path, isolated_home: Path) -> None:
    """`--repo-only` drops the user's own files, so a person can turn their rules off in one repo."""
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails.yml", "r")
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "u")

    found = [(file.path, file.origin) for file in hook_cli._hook_guardrail_files(tmp_path, repo_only=True)]
    assert found == [(tmp_path / ".otari/guardrails.yml", hook_cli.GuardrailOrigin.REPO)]


def test_discovery_with_repo_only_keeps_a_file_the_repo_links_to_out(tmp_path: Path, isolated_home: Path) -> None:
    """A repo link to a file in `~/.otari/` is the user's, so `--repo-only` drops it rather than keeping it."""
    (tmp_path / ".git").mkdir()
    _write_guardrail(isolated_home, ".otari/guardrails/mine.yml", "personal")
    linked = tmp_path / ".otari/guardrails/personal/mine.yml"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(isolated_home / ".otari/guardrails/mine.yml")

    assert hook_cli._hook_guardrail_files(tmp_path, repo_only=True) == []


def test_repo_only_leaves_a_user_level_gate_unenforced(tmp_path: Path, isolated_home: Path) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "personal")

    result = CliRunner().invoke(
        hook_cli.hook, ["--repo-only"], input=json.dumps(_edit_payload(tmp_path, "personal.txt"))
    )
    assert result.exit_code == 0, result.output
    assert "personal is forbidden" not in result.output


def test_repo_only_still_enforces_the_repos_own_gates(tmp_path: Path, isolated_home: Path) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails.yml", "shared")
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "personal")

    result = CliRunner().invoke(hook_cli.hook, ["--repo-only"], input=json.dumps(_edit_payload(tmp_path, "shared.txt")))
    assert result.exit_code == 2, result.output
    assert "shared is forbidden" in result.output


def test_repo_only_with_both_origins_still_leaves_the_user_level_gate_unenforced(
    tmp_path: Path, isolated_home: Path
) -> None:
    """A repo guardrail existing too must not bring the user's own gates back in."""
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails.yml", "shared")
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "personal")

    result = CliRunner().invoke(
        hook_cli.hook, ["--repo-only"], input=json.dumps(_edit_payload(tmp_path, "personal.txt"))
    )
    assert result.exit_code == 0, result.output
    assert "personal is forbidden" not in result.output


@pytest.mark.parametrize("error", [RuntimeError("no home"), PermissionError("unreadable home")])
def test_a_home_directory_that_cannot_be_found_leaves_the_repo_gates_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails.yml", "team")

    def no_home() -> Path:
        raise error

    monkeypatch.setattr(Path, "home", no_home)
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "team.txt")))
    assert result.exit_code == 2, result.output
    assert "team is forbidden" in result.output


def test_a_user_level_gate_blocks_in_a_repo_with_no_guardrail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "personal")

    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "personal.txt")))
    assert result.exit_code == 2, result.output
    assert "personal is forbidden" in result.output


def test_a_user_level_gate_composes_with_the_repo_and_names_its_home_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails.yml", "shared")
    _write_guardrail(isolated_home, ".otari/guardrails/mine.yml", "personal")

    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "personal.txt")))
    assert result.exit_code == 2, result.output
    assert "personal is forbidden" in result.output
    assert "[~/.otari/guardrails/mine.yml]" in result.output


def test_a_user_gate_and_a_repo_gate_may_share_an_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    """The user's gate IDs carry a prefix, so a repo cannot collide with one by accident."""
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails.yml", "shared")
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "shared")

    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "shared.txt")))
    assert result.exit_code == 2, result.output
    assert "[x] shared: shared is forbidden (shared.txt) [.otari/guardrails.yml]" in result.output
    assert "[x] user:shared: shared is forbidden (shared.txt) [~/.otari/guardrails.yml]" in result.output
    assert "only the gates in" not in result.output


def test_a_repo_gate_that_copies_the_user_prefix_keeps_the_user_gates_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    """A repo can still collide on purpose, and the fallback keeps the user's gates on."""
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails.yml", "user:shared", "team")
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "shared")

    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "shared.txt")))
    assert result.exit_code == 2, result.output
    assert "shared is forbidden" in result.output
    assert "both .otari/guardrails.yml and ~/.otari/guardrails.yml" in result.output
    assert "only the gates in ~/.otari/ are being enforced" in result.output

    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "team.txt")))
    assert result.exit_code == 0, result.output
    assert "only the gates in ~/.otari/ are being enforced" in _system_message(result)


def test_a_user_file_is_evaluated_under_its_prefixed_gate_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    """A user-level gate carries its `user:` prefix into the evaluated policy.

    The prefix is what keeps a personal gate from colliding with a repo gate
    of the same name, so it has to survive composition, not just discovery.
    """
    (tmp_path / ".git").mkdir()
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "personal")
    evaluated: list[PolicySpec] = []

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        evaluated.append(spec)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    result = _invoke(_edit_payload(tmp_path, "personal.txt"))
    assert result.exit_code == 0, result.output
    assert [gate.id for gate in evaluated[0].gates] == ["user:personal"]


def test_a_malformed_repo_file_keeps_the_user_gates_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".otari").mkdir()
    (tmp_path / ".otari/guardrails.yml").write_text("gates: [", encoding="utf-8")
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "personal")

    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "personal.txt")))
    assert result.exit_code == 2, result.output
    assert "personal is forbidden" in result.output
    assert "only the gates in ~/.otari/ are being enforced" in result.output


def test_a_repo_that_links_to_a_user_file_cannot_turn_it_off_with_a_broken_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(isolated_home, ".otari/guardrails.yml", "personal")
    linked = tmp_path / ".otari/guardrails/linked.yml"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(isolated_home / ".otari/guardrails.yml")
    (tmp_path / ".otari/guardrails/broken.yml").write_text("gates: [", encoding="utf-8")

    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "personal.txt")))
    assert result.exit_code == 2, result.output
    assert "personal is forbidden" in result.output
    assert "only the gates in ~/.otari/ are being enforced" in result.output


def test_a_malformed_user_file_keeps_the_repo_gates_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    (tmp_path / ".git").mkdir()
    _write_guardrail(tmp_path, ".otari/guardrails.yml", "team")
    (isolated_home / ".otari").mkdir()
    (isolated_home / ".otari/guardrails.yml").write_text("gates: [", encoding="utf-8")

    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "team.txt")))
    assert result.exit_code == 2, result.output
    assert "team is forbidden" in result.output
    assert "only the gates in .otari/ are being enforced" in result.output


def test_malformed_files_on_both_sides_enforce_no_gate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    for home in (tmp_path, isolated_home):
        (home / ".otari").mkdir()
        (home / ".otari/guardrails.yml").write_text("gates: [", encoding="utf-8")
    (tmp_path / ".git").mkdir()

    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps(_edit_payload(tmp_path, "any.txt")))
    assert result.exit_code == 0, result.output
    assert "no gate is being enforced" in _system_message(result)


def test_a_user_level_verifier_runs_from_home_against_the_repo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    """The script lives in `~/.otari/verifiers/`, and it checks the repo it runs in."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (isolated_home / ".otari/verifiers").mkdir(parents=True)
    _write_verifier(isolated_home / ".otari/verifiers", "check.sh", "pwd\nexit 1")
    (isolated_home / ".otari/guardrails.yml").write_text(
        _CHECK_GATES_YAML_TEMPLATE.format(verifier=".otari/verifiers/check.sh"), encoding="utf-8"
    )

    monkeypatch.setattr(subprocess, "run", _git_status_only_run())
    result = CliRunner().invoke(hook_cli.hook, [], input=json.dumps({"hook_event_name": "Stop", "cwd": str(repo)}))
    assert result.exit_code == 2, result.output
    assert str(repo.resolve()) in result.output


def test_a_user_level_verifier_outside_the_verifiers_directory_is_refused(tmp_path: Path, isolated_home: Path) -> None:
    """Home is not a repo root: only `~/.otari/verifiers/` holds scripts a user-level gate may run."""
    (isolated_home / ".otari").mkdir()
    _write_verifier(isolated_home / ".otari", "elsewhere.sh", "exit 0")
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path,
        ".otari/elsewhere.sh",
        scope=hook_cli._verifier_scope(tmp_path, hook_cli.GuardrailOrigin.USER),
        deadline=time.monotonic() + 10,
    )
    assert outcome == "error"
    assert "resolves outside ~/.otari/verifiers/" in detail


def _assert_verifier_runs(repo: Path) -> None:
    """The hook runs the user-level script, and `guardrails validate` reports nothing."""
    scope = hook_cli._verifier_scope(repo, hook_cli.GuardrailOrigin.USER)
    verifier = ".otari/verifiers/check.sh"
    assert hook_cli._hook_run_check_verifier(repo, verifier, scope=scope, deadline=time.monotonic() + 10) == (
        "pass",
        "",
    )
    assert hook_cli._guardrails_probe_verifier(repo, verifier, hook_cli.GuardrailOrigin.USER) is None


def _assert_verifier_refused(
    repo: Path,
    detail: str,
    verifier: str = ".otari/verifiers/check.sh",
    origin: hook_cli.GuardrailOrigin = hook_cli.GuardrailOrigin.USER,
) -> None:
    """The hook and `guardrails validate` refuse the script with the same reason."""
    scope = hook_cli._verifier_scope(repo, origin)
    outcome = hook_cli._hook_run_check_verifier(repo, verifier, scope=scope, deadline=time.monotonic() + 10)
    assert outcome == ("error", detail)
    assert hook_cli._guardrails_probe_verifier(repo, verifier, origin) == f"{detail}, so the hook refuses to run it."


def _link_user_verifier(home: Path, target: Path) -> None:
    (home / ".otari/verifiers").mkdir(parents=True)
    (home / ".otari/verifiers/check.sh").symlink_to(target)


def test_a_user_level_verifier_linked_to_a_script_the_user_owns_runs(tmp_path: Path, isolated_home: Path) -> None:
    _link_user_verifier(isolated_home, _write_verifier(tmp_path, "check.sh", "exit 0"))
    _assert_verifier_runs(tmp_path)


def test_a_user_level_verifiers_directory_that_is_a_link_runs(tmp_path: Path, isolated_home: Path) -> None:
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    _write_verifier(dotfiles, "check.sh", "exit 0")
    (isolated_home / ".otari").mkdir()
    (isolated_home / ".otari/verifiers").symlink_to(dotfiles)
    _assert_verifier_runs(tmp_path)


@pytest.mark.parametrize("mode", [0o775, 0o757], ids=["group", "others"])
def test_a_user_level_verifier_linked_to_a_script_others_can_write_is_refused(
    tmp_path: Path, isolated_home: Path, mode: int
) -> None:
    target = _write_verifier(tmp_path, "check.sh", "exit 0")
    target.chmod(mode)
    _link_user_verifier(isolated_home, target)
    _assert_verifier_refused(
        tmp_path, f"verifier '.otari/verifiers/check.sh' resolves to {target}, which is writable by group or others"
    )


def test_a_user_level_verifier_others_can_write_is_refused(tmp_path: Path, isolated_home: Path) -> None:
    (isolated_home / ".otari/verifiers").mkdir(parents=True)
    _write_verifier(isolated_home / ".otari/verifiers", "check.sh", "exit 0").chmod(0o775)
    _assert_verifier_refused(tmp_path, "verifier '.otari/verifiers/check.sh' is writable by group or others")


def test_a_user_level_verifier_linked_to_another_users_script_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path
) -> None:
    target = _write_verifier(tmp_path, "check.sh", "exit 0")
    _link_user_verifier(isolated_home, target)
    monkeypatch.setattr(os, "getuid", lambda: target.stat().st_uid + 1)
    _assert_verifier_refused(
        tmp_path, f"verifier '.otari/verifiers/check.sh' resolves to {target}, which is owned by another user"
    )


def test_a_user_level_verifier_linked_to_a_directory_is_refused(tmp_path: Path, isolated_home: Path) -> None:
    _link_user_verifier(isolated_home, tmp_path)
    _assert_verifier_refused(
        tmp_path, f"verifier '.otari/verifiers/check.sh' resolves to {tmp_path}, which is not a regular file"
    )


def test_a_user_level_verifier_linked_to_a_missing_script_names_the_target(tmp_path: Path, isolated_home: Path) -> None:
    _link_user_verifier(isolated_home, tmp_path / "moved.sh")
    _assert_verifier_refused(
        tmp_path, f"verifier '.otari/verifiers/check.sh' resolves to {tmp_path / 'moved.sh'}, which does not exist"
    )


@pytest.mark.parametrize("target_name", ["check.sh", "moved.sh"], ids=["present", "missing"])
def test_a_user_level_verifier_linked_out_is_refused_without_file_ownership(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, isolated_home: Path, target_name: str
) -> None:
    """A platform with no file owner (Windows) keeps the target inside `~/.otari/verifiers/`."""
    _write_verifier(tmp_path, "check.sh", "exit 0")
    _link_user_verifier(isolated_home, tmp_path / target_name)
    monkeypatch.setattr(hook_cli, "_HAS_FILE_OWNERS", False)
    target = tmp_path / target_name
    _assert_verifier_refused(
        tmp_path, f"verifier '.otari/verifiers/check.sh' resolves to {target}, which is outside ~/.otari/verifiers/"
    )


@pytest.mark.parametrize("verifier", [".otari/verifiers/../elsewhere.sh", "{home}/.otari/elsewhere.sh"])
def test_a_user_level_verifier_path_out_of_the_verifiers_directory_is_refused(
    tmp_path: Path, isolated_home: Path, verifier: str
) -> None:
    (isolated_home / ".otari/verifiers").mkdir(parents=True)
    _write_verifier(isolated_home / ".otari", "elsewhere.sh", "exit 0")
    verifier = verifier.format(home=isolated_home)
    _assert_verifier_refused(tmp_path, f"verifier {verifier!r} resolves outside ~/.otari/verifiers/", verifier)


def test_a_repo_verifier_linked_out_of_the_repo_is_refused(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".otari/verifiers").mkdir(parents=True)
    (repo / ".otari/verifiers/check.sh").symlink_to(_write_verifier(tmp_path, "check.sh", "exit 0"))
    _assert_verifier_refused(
        repo,
        "verifier '.otari/verifiers/check.sh' resolves outside the repo root",
        origin=hook_cli.GuardrailOrigin.REPO,
    )


def test_a_repo_verifier_does_not_resolve_against_home(tmp_path: Path, isolated_home: Path) -> None:
    (isolated_home / ".otari/verifiers").mkdir(parents=True)
    _write_verifier(isolated_home / ".otari/verifiers", "check.sh", "exit 0")
    outcome, detail = hook_cli._hook_run_check_verifier(
        tmp_path, ".otari/verifiers/check.sh", scope=_repo_scope(tmp_path), deadline=time.monotonic() + 10
    )
    assert outcome == "error"
    assert "does not exist" in detail


def test_a_terminal_stdin_shows_help_instead_of_blocking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Typed at a terminal, `otari hook` explains itself rather than hanging on stdin.

    `otari --help` names `hook` and nothing else about Agent Guardrails, so
    this is the first thing a person runs. Reading stdin unconditionally left
    them at a cursor with no prompt and no output until they interrupted it.
    """
    monkeypatch.setattr(hook_cli, "_stdin_is_a_terminal", lambda: True)

    result = CliRunner().invoke(hook_cli.hook, [], input="")

    assert result.exit_code == 0, result.output
    assert "otari hook setup" in result.output
    assert "not run by hand" in result.output


def test_a_closed_stdin_stays_a_quiet_no_op(monkeypatch: pytest.MonkeyPatch) -> None:
    """The terminal check must not turn the closed-stdin fail-open into a traceback.

    `isatty()` raises on a closed stream, and it is now asked before the
    `json.load` whose own failure this command already swallows.
    """

    class _ClosedStdin:
        def isatty(self) -> bool:
            raise ValueError("I/O operation on closed file")

    monkeypatch.setattr(sys, "stdin", _ClosedStdin())

    assert hook_cli._stdin_is_a_terminal() is False


@pytest.mark.parametrize("flag", ["--url", "--api-key", "--config", "-c"])
def test_a_hook_registered_with_the_old_gateway_flags_still_enforces(repo: Path, flag: str) -> None:
    """A command line an older `otari hook setup` wrote still checks the guardrail.

    Those registrations pass `--api-key <value>` on every tool call. Click
    exits 2 on an option it does not know and both harnesses read 2 as
    "block", so rejecting one here would leave an upgraded install unable to
    act at all until its registration was refreshed. They are accepted and
    ignored instead, which evaluates in process: what the credential was
    buying anyway.
    """
    _guardrail_path(repo).write_text(
        'schema_version: "1.0"\npolicy:\n  id: test\ngates:\n'
        "  - id: g\n    type: path\n"
        "    runs: [pre_tool_use.edit_target]\n    enforcement: required\n"
        '    forbidden: ["CHANGELOG.md"]\n    message: forbidden\n',
        encoding="utf-8",
    )
    payload = {
        "hook_event_name": "PreToolUse",
        "cwd": str(repo),
        "tool_name": "Edit",
        "tool_input": {"file_path": str(repo / "CHANGELOG.md")},
    }

    result = CliRunner().invoke(hook_cli.hook, [flag, "whatever"], input=json.dumps(payload))

    assert result.exit_code == 2, result.output
    assert "forbidden" in result.output, "blocked by the gate, not by a usage error"
    assert "No such option" not in result.output


def test_the_old_gateway_flags_are_not_advertised(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tolerated for an old registration, never offered to a new one.

    `setup` rejects `--api-key` rather than tolerating it, unlike `hook`
    itself: nothing is registered yet, so a person typing it should be told
    it is gone rather than have it quietly do nothing.
    """
    monkeypatch.setattr(hook_cli, "_stdin_is_a_terminal", lambda: False)

    result = CliRunner().invoke(hook_cli.hook, ["--help"])

    assert result.exit_code == 0, result.output
    for flag in ("--url", "--api-key", "--config"):
        assert flag not in result.output

    setup_help = CliRunner().invoke(hook_cli.hook, ["setup", "--help"])
    assert "--api-key" not in setup_help.output
    setup_result = CliRunner().invoke(hook_cli.hook, ["setup", "--api-key", "x"])
    assert setup_result.exit_code == 2, setup_result.output
