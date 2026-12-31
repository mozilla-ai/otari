"""Unit tests for judge-gate CLI backend selection: a gate's own `judge_cli`,
`--judge-cli`/`OTARI_HOOK_JUDGE_CLI`, and the invoking harness's own default,
in that precedence order (see `_hook_collect_judge_verdicts` in
`gateway.cli`). Complements `tests/unit/test_hook_cli.py` (which already
covers the `claude` backend's own call shape end to end) by covering the
selection mechanism itself and the `codex exec` backend's own call shape.
"""

import json
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from click.testing import CliRunner

import otari_agent.hook as hook_cli
from otari_agent.domain.check import PolicyCheckResult
from otari_agent.domain.policy import parse_policy
from otari_agent.domain.types import Enforcement, GateResult, JudgeVerdict, Outcome, PolicySpec
from otari_agent.report import ModelUsage

pytestmark = pytest.mark.usefixtures("isolated_home", "no_otari_env")


def _guardrail_path(root: Path) -> Path:
    """`.otari/guardrails.yml` under `root`, with its parent directory created."""
    path = root / hook_cli.GUARDRAIL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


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
    monkeypatch.setattr(hook_cli, "_hook_judge_log_path", lambda: tmp_path / "judge-calls.log")


def _gates_yaml(judge_cli: str | None = None) -> str:
    judge_cli_line = f"    judge_cli: {judge_cli}\n" if judge_cli is not None else ""
    return (
        "schema_version: '1.0'\n"
        "policy:\n  id: test\n"
        "gates:\n"
        "  - id: g\n"
        "    type: judge\n"
        "    runs: [stop.session]\n"
        "    enforcement: advisory\n"
        "    rubric: r\n"
        f"{judge_cli_line}"
        "    message: m\n"
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / ".git").mkdir()
    return tmp_path


def _git_status_and_diff_run() -> Callable[..., subprocess.CompletedProcess[str]]:
    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "ls-files"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess.run call before the judge CLI itself: {cmd}")

    return fake_run


def _invoke(payload: dict[str, Any], *, harness: str = "claude-code", extra: list[str] | None = None) -> Any:
    args = ["--harness", harness, *(extra or [])]
    return CliRunner().invoke(hook_cli.hook, args, input=json.dumps(payload))


def _capture_evidence(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def fake_check(spec: PolicySpec, **kwargs: Any) -> PolicyCheckResult:
        captured.update(kwargs)
        return _verdict({"blocked": False, "results": []})

    monkeypatch.setattr(hook_cli, "check_policy", fake_check)
    return captured


def test_claude_code_harness_defaults_to_the_claude_backend(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    called_with: list[str] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        result = _git_status_and_diff_run()(cmd, **kwargs) if cmd[0] == "git" else None
        if result is not None:
            return result
        called_with.append(cmd[0])
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("claude", "codex") else None)
    captured = _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code")
    assert result.exit_code == 0, result.output
    assert called_with == ["/usr/bin/claude"]
    assert captured["judge_results"] == [JudgeVerdict(gate_id="g", outcome="pass", reasoning="ok")]


def test_codex_harness_defaults_to_the_codex_backend(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    called_with: list[str] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        result = _git_status_and_diff_run()(cmd, **kwargs) if cmd[0] == "git" else None
        if result is not None:
            return result
        called_with.append(cmd[0])
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("claude", "codex") else None)
    captured = _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="codex")
    assert result.exit_code == 0, result.output
    assert called_with == ["/usr/bin/codex"]
    assert captured["judge_results"] == [JudgeVerdict(gate_id="g", outcome="pass", reasoning="ok")]


def test_codex_exec_is_invoked_read_only_and_non_interactive(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        assert cmd[0] == "/usr/bin/codex"
        assert cmd[1:3] == ["exec", "-"], "prompt goes over stdin, via the '-' pseudo-argument, not a trailing arg"
        assert "--model" not in cmd, (
            "no --judge-model given and no stable 'small codex model' to default to (see "
            "_HOOK_JUDGE_DEFAULT_MODEL's own comment): --model is left off, not guessed"
        )
        assert cmd[cmd.index("--sandbox") + 1] == "read-only"
        assert "--ask-for-approval" not in cmd, "codex exec is headless and rejects the flag"
        assert "--skip-git-repo-check" in cmd, "the judge workdir is a plain directory, not a Git repo"
        assert "--ephemeral" in cmd, "a one-shot judge call must not leave a rollout file behind"
        assert "input" in kwargs, "the prompt is piped over stdin, matching claude -p's own choice"
        assert kwargs.get("cwd") == hook_cli._hook_judge_workdir()
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "fail", "reasoning": "no"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/codex" if name == "codex" else None)
    captured = _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="codex")
    assert result.exit_code == 0, result.output
    assert captured["judge_results"] == [JudgeVerdict(gate_id="g", outcome="fail", reasoning="no")]


_PI_BASE_ARGV = [
    "/usr/bin/pi",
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
_PI_DEFAULT_MODEL_ARGV = ["--provider", "otari", "--model", "nebius:openai/gpt-oss-120b"]


def _pi_events(*content: dict[str, Any], stop_reason: str = "stop", error: str | None = None) -> str:
    """pi `--mode json` output: a user message, then the assistant's, one event per line."""
    assistant: dict[str, Any] = {"role": "assistant", "content": list(content), "stopReason": stop_reason}
    if error is not None:
        assistant["errorMessage"] = error
    events = [
        {"type": "agent_start"},
        {"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "p"}]}},
        {"type": "message_end", "message": assistant},
        {"type": "agent_end", "messages": []},
    ]
    return "\n".join(json.dumps(event) for event in events) + "\n"


def _pi_run(seen: list[tuple[list[str], dict[str, Any]]], stdout: str, returncode: int = 0) -> Any:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        seen.append((cmd, kwargs))
        return subprocess.CompletedProcess(args=cmd, returncode=returncode, stdout=stdout, stderr="boom")

    return fake_run


def test_pi_harness_prefers_pi_then_claude_then_codex() -> None:
    assert hook_cli._JUDGE_CLI_DEFAULT_BY_HARNESS["pi"] == ("pi", "claude", "codex")


def test_pi_harness_defaults_to_the_pi_backend(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    seen: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(subprocess, "run", _pi_run(seen, json.dumps({"outcome": "fail", "reasoning": "no"})))
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    captured = _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="pi")
    assert result.exit_code == 0, result.output
    ((cmd, kwargs),) = seen
    assert cmd == [*_PI_BASE_ARGV, *_PI_DEFAULT_MODEL_ARGV], "the Otari default model, and no --no-extensions"
    assert "--no-extensions" not in cmd
    assert isinstance(kwargs["input"], str) and kwargs["input"], "the prompt is piped over stdin"
    assert kwargs["cwd"] == hook_cli._hook_judge_workdir()
    assert captured["judge_results"] == [JudgeVerdict(gate_id="g", outcome="fail", reasoning="no")]


def test_pi_harness_falls_back_to_claude_then_codex(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    called: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        called.append(cmd[0])
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    _capture_evidence(monkeypatch)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("claude", "codex") else None)
    assert _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="pi").exit_code == 0
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/codex" if name == "codex" else None)
    assert _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="pi").exit_code == 0
    assert called == ["/usr/bin/claude", "/usr/bin/codex"]


def test_judge_model_is_passed_to_pi(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    seen: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(subprocess, "run", _pi_run(seen, json.dumps({"outcome": "pass", "reasoning": "ok"})))
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/pi" if name == "pi" else None)
    _capture_evidence(monkeypatch)
    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="pi", extra=["--judge-model", "otari/fast"])
    assert result.exit_code == 0, result.output
    assert seen[0][0] == [*_PI_BASE_ARGV, "--model", "otari/fast"]


def test_gate_and_flag_can_name_pi_on_a_claude_code_harness(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(judge_cli="pi"), encoding="utf-8")
    seen: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(subprocess, "run", _pi_run(seen, json.dumps({"outcome": "pass", "reasoning": "ok"})))
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    _capture_evidence(monkeypatch)
    assert _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code").exit_code == 0
    assert seen[0][0][0] == "/usr/bin/pi"

    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    seen.clear()
    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code", extra=["--judge-cli", "pi"])
    assert result.exit_code == 0, result.output
    assert seen[0][0][0] == "/usr/bin/pi"


@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ("not json", 0, "pi -p did not return valid JSON"),
        (json.dumps({"outcome": "maybe", "reasoning": "x"}), 0, "unrecognized verdict shape"),
        ("", 1, "pi -p exited 1: boom"),
    ],
)
def test_pi_backend_error_paths(stdout: str, returncode: int, expected: str) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="boom")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, "run", fake_run)
        outcome, reasoning = hook_cli._hook_call_pi_p("/usr/bin/pi", None, "p", deadline=time.monotonic() + 60)
    assert outcome == "error"
    assert expected in reasoning


def test_pi_backend_reads_the_answer_past_the_thinking() -> None:
    stdout = _pi_events(
        {"type": "thinking", "thinking": "The user wants JSON. Must comply."},
        {"type": "text", "text": json.dumps({"outcome": "fail", "reasoning": "no tests"})},
    )

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, "run", fake_run)
        assert hook_cli._hook_call_pi_p("/usr/bin/pi", None, "p", deadline=time.monotonic() + 60) == (
            "fail",
            "no tests",
        )


def test_pi_backend_surfaces_a_model_error_despite_exit_0() -> None:
    # pi exits 0 when the model call itself fails; only the event says so.
    stdout = _pi_events(stop_reason="error", error="400 maximum tokens exceeds the model limit")

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, "run", fake_run)
        outcome, reasoning = hook_cli._hook_call_pi_p("/usr/bin/pi", None, "p", deadline=time.monotonic() + 60)
    assert outcome == "error"
    assert "pi error: 400 maximum tokens exceeds the model limit" in reasoning


def test_pi_backend_timeout_is_an_error() -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, 1)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, "run", fake_run)
        outcome, reasoning = hook_cli._hook_call_pi_p("/usr/bin/pi", None, "p", deadline=time.monotonic() + 60)
    assert outcome == "error"
    assert "pi -p did not respond" in reasoning


def test_pi_backend_with_an_exhausted_deadline_never_runs() -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not run"))
        outcome, _ = hook_cli._hook_call_pi_p("/usr/bin/pi", None, "p", deadline=time.monotonic() - 1)
    assert outcome == "error"


def test_claude_gets_the_haiku_default_model_with_no_override(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        assert cmd[cmd.index("--model") + 1] == hook_cli._HOOK_JUDGE_DEFAULT_MODEL
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)
    _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code")
    assert result.exit_code == 0, result.output


def test_judge_model_flag_overrides_the_default_for_the_codex_backend(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        assert cmd[cmd.index("--model") + 1] == "gpt-6-astra"
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/codex" if name == "codex" else None)
    _capture_evidence(monkeypatch)

    result = _invoke(
        {"hook_event_name": "Stop", "cwd": str(repo)}, harness="codex", extra=["--judge-model", "gpt-6-astra"]
    )
    assert result.exit_code == 0, result.output


def test_a_gates_own_judge_cli_overrides_the_harness_default(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """A gate authored to require codex gets codex even from a Claude Code hook."""
    _guardrail_path(repo).write_text(_gates_yaml(judge_cli="codex"), encoding="utf-8")
    called_with: list[str] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        called_with.append(cmd[0])
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("claude", "codex") else None)
    _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code")
    assert result.exit_code == 0, result.output
    assert called_with == ["/usr/bin/codex"]


def test_judge_cli_flag_overrides_the_harness_default_but_not_a_gates_own(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(judge_cli="claude"), encoding="utf-8")
    called_with: list[str] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        called_with.append(cmd[0])
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("claude", "codex") else None)
    _capture_evidence(monkeypatch)

    # --judge-cli codex would win over the claude-code harness default, but
    # the gate's own judge_cli: claude is more specific still and wins over both.
    result = _invoke(
        {"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code", extra=["--judge-cli", "codex"]
    )
    assert result.exit_code == 0, result.output
    assert called_with == ["/usr/bin/claude"]


def test_judge_cli_flag_overrides_the_harness_default_when_the_gate_has_none(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    called_with: list[str] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        called_with.append(cmd[0])
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("claude", "codex") else None)
    _capture_evidence(monkeypatch)

    result = _invoke(
        {"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code", extra=["--judge-cli", "codex"]
    )
    assert result.exit_code == 0, result.output
    assert called_with == ["/usr/bin/codex"]


def test_judge_cli_falls_back_to_the_next_candidate_when_the_first_is_missing(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(judge_cli="[claude, codex]"), encoding="utf-8")
    called_with: list[str] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        called_with.append(cmd[0])
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    # Only codex is on PATH: claude is the preferred first candidate, but not available.
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/codex" if name == "codex" else None)
    _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code")
    assert result.exit_code == 0, result.output
    assert called_with == ["/usr/bin/codex"]


def test_reports_error_naming_every_candidate_tried_when_none_are_on_path(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(judge_cli="[claude, codex]"), encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", _git_status_and_diff_run())
    monkeypatch.setattr(shutil, "which", lambda name: None)
    captured = _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code")
    assert result.exit_code == 0, result.output
    assert captured["judge_results"] == [
        JudgeVerdict(
            gate_id="g",
            outcome="error",
            reasoning="none of the configured judge CLI(s) were found on PATH: claude, codex",
        )
    ]


def test_dry_run_message_names_the_resolved_harness_default(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", _git_status_and_diff_run())
    captured = _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="codex", extra=["--judge-dry-run"])
    assert result.exit_code == 0, result.output
    assert "real codex call skipped" in captured["judge_results"][0].reasoning


def test_judge_cli_flag_ignores_an_unsupported_backend_without_blocking(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    """Exit 2 reads as a block, so a mistyped flag runs the harness default and names the choices."""
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    backends: list[str] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            return _git_status_and_diff_run()(cmd, **kwargs)
        backends.append(cmd[0])
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}" if name == "claude" else None)
    captured = _capture_evidence(monkeypatch)

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, extra=["--judge-cli", "gemini"])

    assert result.exit_code == 0, result.output
    assert backends == ["/usr/bin/claude"], "the mistyped list falls back to the harness default"
    assert captured["judge_results"] == [JudgeVerdict(gate_id="g", outcome="pass", reasoning="ok")]
    assert "claude" in result.output and "codex" in result.output


def test_judge_gates_run_concurrently_not_sequentially(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """Five judge gates must all be in flight at once: `_hook_collect_judge_verdicts`
    runs them through a `ThreadPoolExecutor` (`_HOOK_GATE_MAX_WORKERS`), not one
    after another. Also pins that results keep declaration order despite running
    out of order (`ThreadPoolExecutor.map` guarantees this; completion order would
    not).

    A barrier every fake call must reach before any returns proves the overlap
    directly. A wall-clock bound did not: on a loaded runner, scheduling overhead
    alone pushed a concurrent run past it.
    """
    gate_count = 5
    gates_yaml = "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n" + "".join(
        f"  - id: g{i}\n    type: judge\n"
        "    runs: [stop.session]\n    enforcement: advisory\n    rubric: r{i}\n    message: m{i}\n"
        for i in range(gate_count)
    )

    monkeypatch.setattr(hook_cli, "_hook_collect_diff", lambda repo_root, diff_range: "diff")
    # Sequential execution leaves the first caller alone at the barrier until
    # the timeout breaks it, so the test fails rather than hangs.
    barrier = threading.Barrier(gate_count, timeout=10)

    def fake_run_judge(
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
        barrier.wait()
        return "pass", f"checked {rubric}"

    monkeypatch.setattr(hook_cli, "_hook_run_judge", fake_run_judge)

    results = hook_cli._hook_collect_judge_verdicts(
        parse_policy(gates_yaml, source="test.yml"),
        hook_cli._JudgedChange(repo, []),
        hook_cli._JudgeSettings(max_gates=hook_cli._HOOK_JUDGE_DEFAULT_MAX_GATES),
    )

    assert [result.gate_id for result in results] == [f"g{i}" for i in range(gate_count)]
    assert all(result.outcome == "pass" for result in results)


_JUDGE_AND_DETERMINISTIC_YAML = (
    "schema_version: '1.0'\n"
    "policy:\n  id: test\n"
    "gates:\n"
    "  - id: g\n"
    "    type: judge\n"
    "    runs: [stop.session]\n"
    "    enforcement: advisory\n"
    "    rubric: r\n"
    "    message: m\n"
    "  - id: ran-the-tests\n"
    "    type: command_if_changed\n"
    "    runs: [stop.session]\n"
    "    enforcement: advisory\n"
    "    when_changed: ['src/**']\n"
    "    require: ['make test']\n"
    "    message: You changed src but never ran the tests.\n"
)


def _advisory_failures(monkeypatch: pytest.MonkeyPatch, results: list[dict[str, Any]]) -> None:
    """Answer the check with advisory failures only, so nothing blocks and the turn ends at exit 0."""
    monkeypatch.setattr(hook_cli, "check_policy", lambda *a, **k: _verdict({"blocked": False, "results": results}))
    monkeypatch.setattr(subprocess, "run", _git_status_and_diff_run())
    monkeypatch.setattr(shutil, "which", lambda name: None)


def test_a_failing_judge_gate_reaches_the_model_as_additional_context(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    """A judge gate is advisory by construction, so exit 2 is a channel it can never take.

    `additionalContext` is the one Stop field that puts a finding in front of
    the model without blocking the turn. Without it the model's own review of
    the turn reaches everybody except the agent that could act on it, which is
    the reason a rubric is written in the first place. The reasoning travels
    too, not just the gate's fixed `message`: which line the judge objected to
    is the whole of what makes the finding actionable.
    """
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    _advisory_failures(
        monkeypatch,
        [
            {
                "gate_id": "g",
                "enforcement": "advisory",
                "outcome": "fail",
                "message": "m",
                "detail": "The endpoint at src/module.py:42 calls db.query() directly.",
            }
        ],
    )

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    context = payload["hookSpecificOutput"]["additionalContext"]
    assert payload["hookSpecificOutput"]["hookEventName"] == "Stop"
    assert "src/module.py:42" in context
    assert "m" in context
    # The person keeps their own channel: this adds a reader rather than
    # moving the finding from one to the other.
    assert "src/module.py:42" in payload["systemMessage"]


def test_a_deterministic_advisory_gate_stays_out_of_additional_context(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    """An author who wrote `advisory` on a gate that could have said `required` chose the quiet channel.

    Only a judge gate is denied `required` by the parser, so only a judge gate
    is owed a channel it did not choose to give up.
    """
    _guardrail_path(repo).write_text(_JUDGE_AND_DETERMINISTIC_YAML, encoding="utf-8")
    _advisory_failures(
        monkeypatch,
        [
            {
                "gate_id": "ran-the-tests",
                "enforcement": "advisory",
                "outcome": "fail",
                "message": "You changed src but never ran the tests.",
            }
        ],
    )

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert "hookSpecificOutput" not in payload
    assert "never ran the tests" in payload["systemMessage"]


def test_additional_context_carries_the_judge_finding_alone(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    """Both kinds failing on one Stop must not collapse into one channel.

    The model is handed what it is owed and nothing else, so an advisory
    finding its author aimed at a person does not become an instruction to the
    agent by riding along beside a judge's.
    """
    _guardrail_path(repo).write_text(_JUDGE_AND_DETERMINISTIC_YAML, encoding="utf-8")
    _advisory_failures(
        monkeypatch,
        [
            {"gate_id": "g", "enforcement": "advisory", "outcome": "fail", "message": "judge says no"},
            {
                "gate_id": "ran-the-tests",
                "enforcement": "advisory",
                "outcome": "fail",
                "message": "You changed src but never ran the tests.",
            },
        ],
    )

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    context = payload["hookSpecificOutput"]["additionalContext"]
    assert "judge says no" in context
    assert "never ran the tests" not in context
    # The person still gets both, which is what systemMessage was always for.
    assert "judge says no" in payload["systemMessage"]
    assert "never ran the tests" in payload["systemMessage"]


def test_a_judge_gate_that_could_not_run_is_not_reported_to_the_model(
    monkeypatch: pytest.MonkeyPatch, repo: Path
) -> None:
    """`error` means the model call produced no verdict, so no rubric was evaluated.

    Passing it on as a judge finding would invent one, and the agent can do
    nothing about a judge that failed to run in any case. The person still
    hears it on `systemMessage`, which is where a guardrail that could not run
    has always been reported.
    """
    _guardrail_path(repo).write_text(_gates_yaml(), encoding="utf-8")
    _advisory_failures(
        monkeypatch,
        [
            {
                "gate_id": "g",
                "enforcement": "advisory",
                "outcome": "error",
                "message": "m",
                "detail": "claude exited 1: prompt is too long",
            }
        ],
    )

    result = _invoke({"hook_event_name": "Stop", "cwd": str(repo)}, harness="claude-code")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert "hookSpecificOutput" not in payload
    assert "prompt is too long" in payload["systemMessage"]


def test_claude_p_answers_inside_its_json_envelope_with_what_it_used(monkeypatch: pytest.MonkeyPatch) -> None:
    envelope = {
        "type": "result",
        "result": '```json\n{"outcome": "fail", "reasoning": "an em dash"}\n```',
        "modelUsage": {
            "claude-haiku-4-5-20251001": {
                "inputTokens": 9,
                "outputTokens": 111,
                "cacheReadInputTokens": 20,
                "cacheCreationInputTokens": 6_684,
            }
        },
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr=""),
    )
    usage: list[ModelUsage] = []

    verdict = hook_cli._hook_call_claude_p(
        "/usr/bin/claude", "claude-haiku-4-5-20251001", "prompt", deadline=time.monotonic() + 30, usage=usage
    )

    assert verdict == ("fail", "an em dash")
    assert usage == [
        ModelUsage(
            provider="anthropic",
            model="claude-haiku-4-5-20251001",
            input_tokens=9,
            output_tokens=111,
            cache_read_tokens=20,
            cache_write_tokens=6_684,
        )
    ]


def test_claude_p_output_that_is_no_envelope_is_read_as_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"outcome": "pass", "reasoning": "ok"}), stderr=""
        ),
    )
    usage: list[ModelUsage] = []

    verdict = hook_cli._hook_call_claude_p(
        "/usr/bin/claude", "m", "prompt", deadline=time.monotonic() + 30, usage=usage
    )

    assert verdict == ("pass", "ok")
    assert usage == []


def test_a_failed_claude_p_envelope_with_no_answer_keeps_its_output_as_the_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    envelope = json.dumps({"type": "result", "is_error": True, "subtype": "error_during_execution"})
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout=envelope, stderr="")
    )

    outcome, reasoning = hook_cli._hook_call_claude_p("/usr/bin/claude", "m", "prompt", deadline=time.monotonic() + 30)

    assert outcome == "error"
    assert "error_during_execution" in reasoning


def test_a_retried_judge_reports_one_total_per_model(monkeypatch: pytest.MonkeyPatch, repo: Path) -> None:
    gates_yaml = (
        "schema_version: '1.0'\npolicy:\n  id: test\ngates:\n"
        "  - id: g\n    type: judge\n    runs: [stop.session]\n    enforcement: advisory\n"
        "    rubric: r\n    message: m\n"
    )
    monkeypatch.setattr(hook_cli, "_hook_collect_diff", lambda repo_root, diff_range: "diff")

    def fake_run_judge(*args: Any, usage: list[ModelUsage] | None = None, **kwargs: Any) -> tuple[str, str]:
        assert usage is not None
        usage.append(ModelUsage("anthropic", "claude-haiku-4-5-20251001", 100, 0))
        usage.append(ModelUsage("anthropic", "claude-sonnet-4-5", 300, 20))
        usage.append(ModelUsage("anthropic", "claude-haiku-4-5-20251001", 50, 10, cache_write_tokens=5))
        return "pass", "ok"

    monkeypatch.setattr(hook_cli, "_hook_run_judge", fake_run_judge)
    runs: dict[str, Any] = {}

    hook_cli._hook_collect_judge_verdicts(
        parse_policy(gates_yaml, source="test.yml"),
        hook_cli._JudgedChange(repo, []),
        hook_cli._JudgeSettings(max_gates=5),
        runs,
    )

    [run] = runs.values()
    assert run.started_ns <= run.ended_ns
    assert run.usage == (
        ModelUsage("anthropic", "claude-sonnet-4-5", 300, 20),
        ModelUsage("anthropic", "claude-haiku-4-5-20251001", 150, 10, cache_write_tokens=5),
    )
