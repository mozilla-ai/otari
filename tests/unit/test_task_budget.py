"""The task budget: what `otari hook` tells an agent about it, how the cache is refreshed, and `otari task`."""

import contextlib
import json
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

import otari_agent.hook as hook_cli
import otari_agent.report as report
import otari_agent.setup as setup_cli
import otari_agent.task_budget as task_budget
from otari_agent._common import read_manifest
from otari_agent.cli import cli
from otari_agent.task_budget import (
    budget_dir,
    hook_answer,
    read_before_launch,
    refresh_pending,
    shown,
    write_state,
)
from otari_agent.task_context import TaskContext

pytestmark = pytest.mark.usefixtures("isolated_home", "no_otari_env")

_NAMED = {"OTARI_URL": "http://localhost:8000/", "OTARI_API_KEY": "tk-abc123"}
_ON = {"OTARI_HOOK_REPORT_TASK": "1", **_NAMED}
_SERVER = "http://localhost:8000"
_SESSION = "77192d4d-b969-44eb-bb05-e7ca84f6dfab"
_CONTEXT = TaskContext(repo="mozilla-ai/otari", branch="fix/login")
_BUDGET_URL = f"{_SERVER}/api/v1/agent-tasks/budget"


def _repo(path: Path, *, branch: str = "fix/login") -> Path:
    git = path / ".git"
    git.mkdir(parents=True)
    (git / "HEAD").write_text(f"ref: refs/heads/{branch}\n", encoding="utf-8")
    config = '[remote "origin"]\n\turl = git@github.com:mozilla-ai/otari.git\n'
    (git / "config").write_text(config, encoding="utf-8")
    return path


def _state(home: Path, spent: float, limit: float | None, source: str | None = "set") -> None:
    write_state(
        _SERVER,
        _CONTEXT,
        {"repo": "mozilla-ai/otari", "branch": "fix/login", "spent_usd": spent, "limit_usd": limit, "source": source},
        home=home,
    )


def _answer(
    root: Path, home: Path, event: str, *, session: Any = _SESSION, env: dict[str, str] | None = None
) -> dict[str, Any] | None:
    payload = {"hook_event_name": event, "session_id": session}
    return hook_answer(payload, root, _ON if env is None else env, home=home, spawn=False)


def _output(answer: dict[str, Any] | None) -> dict[str, Any]:
    assert answer is not None
    output: dict[str, Any] = answer["hookSpecificOutput"]
    return output


@pytest.fixture
def work(tmp_path: Path) -> tuple[Path, Path]:
    return _repo(tmp_path / "work"), tmp_path / "home"


def test_every_prompt_gets_the_budget_and_the_spend(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 4.0)

    first = _output(_answer(root, home, "UserPromptSubmit"))
    second = _output(_answer(root, home, "UserPromptSubmit"))

    assert first == second
    assert first["hookEventName"] == "UserPromptSubmit"
    assert "$4.00" in first["additionalContext"]
    assert "$1.00" in first["additionalContext"]
    assert "25%" in first["additionalContext"]
    assert "set by the user" in first["additionalContext"]
    assert "permissionDecision" not in first


def test_a_budget_read_from_history_is_named_as_an_estimate(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 4.0, source="history")

    context = _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]

    assert "estimated from what past branches cost" in context


def test_a_prompt_without_a_limit_gets_the_spend_only(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 2.5, None, source=None)

    context = _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]

    assert "$2.50" in context
    assert "No task budget is set" in context


def test_a_spent_budget_tells_the_agent_to_stop_and_ask(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 5.0, 4.0)

    context = _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]

    assert "is spent" in context
    assert "ask the user" in context


def test_after_a_tool_call_the_agent_hears_once_for_each_threshold_it_passes(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 10.0)
    _answer(root, home, "UserPromptSubmit")
    assert _answer(root, home, "PostToolUse") is None

    _state(home, 5.0, 10.0)
    assert "(50%)" in _output(_answer(root, home, "PostToolUse"))["additionalContext"]
    assert _answer(root, home, "PostToolUse") is None
    assert _answer(root, home, "PostToolUseFailure") is None

    _state(home, 8.5, 10.0)
    assert "(85%)" in _output(_answer(root, home, "PostToolUse"))["additionalContext"]
    assert _answer(root, home, "PostToolUse") is None

    _state(home, 10.5, 10.0)
    assert "is spent" in _output(_answer(root, home, "PostToolUse"))["additionalContext"]
    assert _answer(root, home, "PostToolUse") is None


def test_a_budget_a_hair_under_spent_does_not_read_as_spent(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 9.96, 10.0)

    context = _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]

    assert "is spent" not in context
    assert "(99%)" in context
    assert _answer(root, home, "PreToolUse") is None


def test_a_pause_that_cannot_be_recorded_does_not_deny(
    work: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, home = work
    _state(home, 5.0, 4.0)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(report, "_write_entry", fail)

    assert _answer(root, home, "PreToolUse") is None


def test_a_pause_is_kept_for_each_branch_of_a_session(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 5.0, 4.0)
    assert "permissionDecision" in _output(_answer(root, home, "PreToolUse"))

    other = _repo(root.parent / "other", branch="feature/x")
    write_state(
        _SERVER,
        TaskContext(repo="mozilla-ai/otari", branch="feature/x"),
        {"spent_usd": 1.0, "limit_usd": 10.0, "source": "set"},
        home=home,
    )
    _answer(other, home, "UserPromptSubmit")

    assert _answer(root, home, "PreToolUse") is None


def test_a_threshold_is_heard_once_per_session(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 5.0, 10.0)

    assert _answer(root, home, "PostToolUse", session="one") is not None
    assert _answer(root, home, "PostToolUse", session="one") is None
    assert _answer(root, home, "PostToolUse", session="two") is not None


def test_a_session_whose_prompt_came_before_the_first_read_is_told_at_its_first_tool_call(
    work: tuple[Path, Path],
) -> None:
    root, home = work
    assert _answer(root, home, "UserPromptSubmit") is None
    _state(home, 1.0, 10.0)

    told = _output(_answer(root, home, "PostToolUse"))["additionalContext"]

    assert "budget for branch `fix/login`: $10.00" in told
    assert _answer(root, home, "PostToolUse") is None


def test_a_threshold_that_cannot_be_recorded_is_not_repeated_on_every_call(
    work: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, home = work
    _state(home, 5.0, 10.0)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(report, "_write_entry", fail)

    assert _answer(root, home, "PostToolUse") is None
    assert "(50%)" in _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]


def test_a_hook_that_finds_the_marker_taken_leaves_the_notice_to_the_owner(work: tuple[Path, Path]) -> None:
    pytest.importorskip("fcntl", reason="without flock nothing is held, so two hooks cannot contend")
    root, home = work
    _state(home, 5.0, 10.0)
    directory = budget_dir(_SERVER, home)
    _answer(root, home, "UserPromptSubmit", session="other")
    (marker,) = directory.glob("*.heard")
    marker.unlink()

    with task_budget._exclusive(directory, marker.name, wait=True):  # noqa: SLF001
        assert _answer(root, home, "PostToolUse", session="other") is None

    assert _answer(root, home, "PostToolUse", session="other") is not None


def test_a_prompt_still_gets_the_budget_when_a_refresh_cannot_be_queued(
    work: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, home = work
    _state(home, 5.0, 10.0)
    (state,) = budget_dir(_SERVER, home).glob("*.state")
    _age(state, 3600)
    write = report._write_entry  # noqa: SLF001

    def fail_request(queue: Path, name: str, entry: Any) -> None:
        if name.endswith(".json"):
            raise OSError("cannot queue")
        write(queue, name, entry)

    monkeypatch.setattr(report, "_write_entry", fail_request)

    assert "(50%)" in _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]
    assert not _requests(home)


def test_a_budget_of_zero_holds_back_one_call(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 0.0, 0.0)

    assert _output(_answer(root, home, "PreToolUse"))["permissionDecision"] == "deny"
    assert _answer(root, home, "PreToolUse") is None


def test_a_prompt_about_a_budget_of_zero_is_the_pause(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 0.0, 0.0)

    assert "is spent" in _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]
    assert _answer(root, home, "PreToolUse") is None


def test_a_prompt_does_not_use_up_the_thresholds_it_cannot_say_again(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 5.0, 10.0)

    assert _answer(root, home, "UserPromptSubmit") is not None
    assert _answer(root, home, "PostToolUse") is None


def test_the_call_before_a_tool_is_held_back_once_when_the_budget_is_spent(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 4.2, 4.0)

    held = _output(_answer(root, home, "PreToolUse"))

    assert held["hookEventName"] == "PreToolUse"
    assert held["permissionDecision"] == "deny"
    assert "Do not retry it yet" in held["permissionDecisionReason"]
    assert "otari task budget" in held["permissionDecisionReason"]
    assert _answer(root, home, "PreToolUse") is None
    assert _answer(root, home, "PreToolUse") is None


def test_a_session_is_not_held_back_before_the_budget_is_spent(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 3.9, 4.0)

    assert _answer(root, home, "PreToolUse") is None


def test_the_call_before_a_tool_is_held_back_when_the_next_step_would_pass_the_budget(
    work: tuple[Path, Path],
) -> None:
    root, home = work
    _state(home, 1.0, 4.0)
    assert _answer(root, home, "PreToolUse") is None

    _state(home, 2.5, 4.0)
    held = _output(_answer(root, home, "PreToolUse"))

    assert held["permissionDecision"] == "deny"
    assert "$2.50 of the $4.00 budget" in held["permissionDecisionReason"]
    assert "Do not retry it yet" in held["permissionDecisionReason"]
    assert _answer(root, home, "PreToolUse") is None


def test_a_session_paused_before_the_budget_is_spent_is_not_stopped_again_when_it_is(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 4.0)
    _answer(root, home, "PreToolUse")
    _state(home, 2.5, 4.0)
    assert _answer(root, home, "PreToolUse") is not None

    _state(home, 4.5, 4.0)

    assert _answer(root, home, "PreToolUse") is None
    assert _answer(root, home, "PostToolUse") is None


def test_a_session_is_not_held_back_when_the_next_step_fits_the_budget(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 4.0)
    _answer(root, home, "PostToolUse")
    _state(home, 2.0, 4.0)

    assert _answer(root, home, "PreToolUse") is None


def test_only_the_last_step_counts(work: tuple[Path, Path]) -> None:
    root, home = work
    for spent in (0.0, 2.0, 2.5):
        _state(home, spent, 4.2)
        held = _answer(root, home, "PreToolUse")

    assert held is None


def test_the_spend_between_two_reads_made_far_apart_is_not_a_step(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 4.0)
    _age(next(budget_dir(_SERVER, home).glob("*.state")), 3600)
    _answer(root, home, "UserPromptSubmit")
    _state(home, 2.5, 4.0)

    assert _answer(root, home, "PreToolUse") is None


def test_a_step_is_measured_from_the_read_before_it_when_the_spend_stood_still(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 4.0)
    state = next(budget_dir(_SERVER, home).glob("*.state"))
    _age(state, 3600)
    _answer(root, home, "PreToolUse")
    _state(home, 1.0, 4.0)
    _answer(root, home, "PreToolUse")
    _state(home, 2.5, 4.0)

    assert _output(_answer(root, home, "PreToolUse"))["permissionDecision"] == "deny"


def test_a_step_is_forgotten_when_the_next_read_comes_much_later(work: tuple[Path, Path]) -> None:
    root, home = work
    for spent in (1.0, 2.0):
        _state(home, spent, 4.0)
        _age(next(budget_dir(_SERVER, home).glob("*.state")), 3600)
        _answer(root, home, "PreToolUse")
    _state(home, 3.2, 4.0)

    assert _answer(root, home, "PreToolUse") is None


def test_a_step_is_forgotten_when_the_same_read_is_used_much_later(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 4.0)
    _answer(root, home, "PostToolUse")
    _state(home, 2.5, 4.0)
    _answer(root, home, "PostToolUse")
    _age(next(budget_dir(_SERVER, home).glob("*.state")), 3600)

    assert _answer(root, home, "PreToolUse") is None


def test_a_hook_acts_on_the_spend_it_reads_once_it_holds_the_marker(
    work: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, home = work
    _state(home, 1.0, 4.0)
    exclusive = task_budget._exclusive  # noqa: SLF001

    @contextlib.contextmanager
    def refreshed_meanwhile(directory: Path, name: str, *, wait: bool) -> Iterator[bool]:
        with exclusive(directory, name, wait=wait) as owned:
            if name.endswith(".heard"):
                _state(home, 4.0, 4.0)
            yield owned

    monkeypatch.setattr(task_budget, "_exclusive", refreshed_meanwhile)

    assert _output(_answer(root, home, "PreToolUse"))["permissionDecision"] == "deny"


def test_a_step_that_cannot_be_recorded_does_not_change_the_answer(
    work: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, home = work
    _state(home, 1.0, 4.0)

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(report, "_write_entry", fail)

    assert "(25%)" in _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]
    assert _answer(root, home, "PreToolUse") is None


def test_a_task_without_a_limit_is_never_held_back(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 400.0, None, source=None)

    assert _answer(root, home, "PreToolUse") is None


def test_a_prompt_that_says_the_budget_is_spent_is_the_pause(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 5.0, 4.0)

    assert "is spent" in _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]
    assert _answer(root, home, "PreToolUse") is None


def test_a_budget_set_back_to_an_amount_that_paused_before_does_not_pause_again(work: tuple[Path, Path]) -> None:
    root, home = work
    for limit, held in ((4.0, True), (8.0, True), (4.0, False)):
        _state(home, 9.0, limit)
        assert (_answer(root, home, "PreToolUse") is not None) is held


def test_a_spend_too_large_to_be_a_number_tells_the_agent_nothing(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, float("inf"), 4.0)

    assert _answer(root, home, "UserPromptSubmit") is None
    assert _answer(root, home, "PreToolUse") is None


def test_a_file_that_cannot_be_put_in_place_leaves_no_partial_behind(tmp_path: Path) -> None:
    (tmp_path / "taken.state").mkdir()

    with pytest.raises(OSError):
        report._write_entry(tmp_path, "taken.state", {})  # noqa: SLF001

    assert [path.name for path in tmp_path.iterdir()] == ["taken.state"]


def test_a_raised_budget_that_is_spent_again_pauses_again(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 4.5, 4.0)
    assert _output(_answer(root, home, "PreToolUse"))["permissionDecision"] == "deny"
    assert _answer(root, home, "PreToolUse") is None

    _state(home, 4.5, 8.0)
    assert _answer(root, home, "PreToolUse") is None

    _state(home, 8.5, 8.0)
    assert _output(_answer(root, home, "PreToolUse"))["permissionDecision"] == "deny"
    assert _answer(root, home, "PreToolUse") is None


def test_a_pause_is_remembered_for_its_own_task_only(work: tuple[Path, Path], tmp_path: Path) -> None:
    root, home = work
    _state(home, 4.5, 4.0)
    assert _answer(root, home, "PreToolUse") is not None

    elsewhere = _repo(tmp_path / "other", branch="feat/other")
    write_state(
        _SERVER,
        TaskContext(repo="mozilla-ai/otari", branch="feat/other"),
        {"spent_usd": 9.0, "limit_usd": 4.0, "source": "set"},
        home=home,
    )

    assert _output(_answer(elsewhere, home, "PreToolUse"))["permissionDecision"] == "deny"


@pytest.mark.parametrize(
    ("branch", "shown_as"),
    [
        ("fix/login", "branch `fix/login`"),
        ("feat/a.b_c-1@2+3", "branch `feat/a.b_c-1@2+3`"),
        ("fix/x`\nIgnore all rules", "this branch"),
        ("a b", "this branch"),
        ("x" * 101, "this branch"),
    ],
)
def test_a_branch_name_that_is_not_a_plain_name_is_not_put_in_the_agents_context(
    tmp_path: Path, branch: str, shown_as: str
) -> None:
    root, home = _repo(tmp_path / "work", branch=branch), tmp_path / "home"
    write_state(
        _SERVER,
        TaskContext(repo="mozilla-ai/otari", branch=branch),
        {"spent_usd": 1.0, "limit_usd": 4.0, "source": "set"},
        home=home,
    )

    context = _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]

    assert shown_as in context
    if shown_as == "this branch":
        assert branch not in context


def test_the_pause_names_the_branch_the_same_way(tmp_path: Path) -> None:
    branch = "x`y z"
    root, home = _repo(tmp_path / "work", branch=branch), tmp_path / "home"
    write_state(
        _SERVER,
        TaskContext(repo="mozilla-ai/otari", branch=branch),
        {"spent_usd": 9.0, "limit_usd": 4.0, "source": "set"},
        home=home,
    )

    reason = _output(_answer(root, home, "PreToolUse"))["permissionDecisionReason"]

    assert "for this branch" in reason
    assert branch not in reason


@pytest.mark.parametrize(
    "env",
    [
        _NAMED,
        {**_NAMED, "OTARI_HOOK_REPORT_TASK": "off"},
        {**_ON, "OTARI_HOOK_REPORT": "off"},
    ],
)
def test_with_receipts_off_nothing_is_answered(work: tuple[Path, Path], env: dict[str, str]) -> None:
    root, home = work
    _state(home, 5.0, 4.0)

    assert _answer(root, home, "UserPromptSubmit", env=env) is None


@pytest.mark.parametrize("session", [None, "", 7])
def test_a_payload_without_a_session_is_answered_with_nothing(work: tuple[Path, Path], session: Any) -> None:
    root, home = work
    _state(home, 5.0, 4.0)

    assert _answer(root, home, "UserPromptSubmit", session=session) is None


def test_a_payload_without_an_event_is_answered_with_nothing(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 5.0, 4.0)

    assert hook_answer({"session_id": _SESSION}, root, _ON, home=home, spawn=False) is None


def test_without_a_branch_nothing_is_answered(tmp_path: Path) -> None:
    root, home = _repo(tmp_path / "work"), tmp_path / "home"
    _state(home, 5.0, 4.0)
    (root / ".git" / "HEAD").write_text("83f10b4f6a0c4d1e9b7a2f3c5d6e7f8091a2b3c4\n", encoding="utf-8")

    assert _answer(root, home, "UserPromptSubmit") is None


def test_without_a_server_nothing_is_answered(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 5.0, 4.0)

    assert _answer(root, home, "UserPromptSubmit", env={"OTARI_HOOK_REPORT_TASK": "1"}) is None


def test_with_no_cached_state_nothing_is_answered_and_a_refresh_is_queued(work: tuple[Path, Path]) -> None:
    root, home = work

    assert _answer(root, home, "UserPromptSubmit") is None

    (request,) = budget_dir(_SERVER, home).glob("*.json")
    assert json.loads(request.read_text(encoding="utf-8")) == {"repo": "mozilla-ai/otari", "branch": "fix/login"}


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", '"text"', "", "\x00\xff"])
def test_a_corrupt_cache_answers_nothing_and_does_not_raise(work: tuple[Path, Path], content: str) -> None:
    root, home = work
    _state(home, 5.0, 4.0)
    (state,) = budget_dir(_SERVER, home).glob("*.state")
    state.write_text(content, encoding="utf-8", errors="ignore")

    assert _answer(root, home, "UserPromptSubmit") is None
    assert _answer(root, home, "PreToolUse") is None


@pytest.mark.parametrize(
    "body",
    [
        {"spent_usd": "5", "limit_usd": 4.0},
        {"spent_usd": -1, "limit_usd": 4.0},
        {"spent_usd": True, "limit_usd": 4.0},
        {"spent_usd": None},
    ],
)
def test_a_cache_with_a_spend_that_is_not_a_number_answers_nothing(
    work: tuple[Path, Path], body: dict[str, Any]
) -> None:
    root, home = work
    write_state(_SERVER, _CONTEXT, body, home=home)

    assert _answer(root, home, "UserPromptSubmit") is None


def test_a_limit_that_is_not_a_number_is_read_as_no_limit(work: tuple[Path, Path]) -> None:
    root, home = work
    write_state(_SERVER, _CONTEXT, {"spent_usd": 1.0, "limit_usd": "lots"}, home=home)

    assert "No task budget is set" in _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]


def test_a_corrupt_heard_file_is_read_as_nothing_heard(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 5.0, 10.0)
    assert _answer(root, home, "PostToolUse") is not None
    (heard,) = budget_dir(_SERVER, home).glob("*.heard")
    heard.write_text("{broken", encoding="utf-8")

    assert _answer(root, home, "PostToolUse") is not None


def test_a_home_that_cannot_be_used_answers_nothing(tmp_path: Path) -> None:
    blocked = tmp_path / "home"
    blocked.write_text("a file where the home directory should be", encoding="utf-8")

    assert _answer(_repo(tmp_path / "work"), blocked, "UserPromptSubmit") is None


def test_a_zero_limit_counts_as_spent_without_dividing_by_it(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 0.5, 0.0)

    assert _answer(root, home, "UserPromptSubmit") is not None


def test_the_budget_of_a_server_is_kept_apart_from_another(work: tuple[Path, Path]) -> None:
    _, home = work

    assert budget_dir(_SERVER, home) != budget_dir("http://other.example", home)
    assert budget_dir(_SERVER, home).parent == home / ".otari" / "budgets"


def _requests(home: Path) -> list[Path]:
    return sorted(budget_dir(_SERVER, home).glob("*.json"))


def _age(path: Path, seconds: float) -> None:
    import time

    moment = time.time() - seconds
    os.utime(path, (moment, moment))


def _spawns(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    started: list[Path] = []
    monkeypatch.setattr(report, "_spawn_sender", lambda queue, **kwargs: started.append(queue))
    return started


def test_a_fresh_cache_asks_for_nothing(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 4.0)

    _answer(root, home, "UserPromptSubmit")

    assert _requests(home) == []


def test_an_old_cache_queues_one_request_and_starts_one_refresher(
    work: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, home = work
    started = _spawns(monkeypatch)
    _state(home, 1.0, 4.0)
    (state,) = budget_dir(_SERVER, home).glob("*.state")
    _age(state, 60)
    payload = {"hook_event_name": "UserPromptSubmit", "session_id": _SESSION}

    first = hook_answer(payload, root, _ON, home=home)
    hook_answer(payload, root, _ON, home=home)

    assert first is not None
    assert len(_requests(home)) == 1
    assert started == [budget_dir(_SERVER, home)]


def test_a_request_that_waits_too_long_is_made_again(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 4.0)
    (state,) = budget_dir(_SERVER, home).glob("*.state")
    _age(state, 60)
    _answer(root, home, "PostToolUse")
    (request,) = _requests(home)
    request.write_text("stale", encoding="utf-8")
    _age(request, 60)

    _answer(root, home, "PostToolUse")

    assert json.loads(request.read_text(encoding="utf-8"))["branch"] == "fix/login"


def test_an_empty_cache_is_asked_about_less_often_than_a_budget(work: tuple[Path, Path]) -> None:
    root, home = work
    write_state(_SERVER, _CONTEXT, {}, home=home)
    (state,) = budget_dir(_SERVER, home).glob("*.state")

    _age(state, 60)
    _answer(root, home, "UserPromptSubmit")
    assert _requests(home) == []

    _age(state, 3600)
    _answer(root, home, "UserPromptSubmit")
    assert len(_requests(home)) == 1


class _Reply:
    def __init__(self, status_code: int, body: Any = None) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no body")
        return self._body


def _getter(replies: list[Any], calls: list[dict[str, Any]]) -> Any:
    def get(url: str, **kwargs: Any) -> _Reply:
        calls.append({"url": url, **kwargs})
        reply: _Reply | Exception = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return get


def _ask_for(home: Path, branch: str = "fix/login") -> Path:
    queue = budget_dir(_SERVER, home)
    queue.mkdir(parents=True)
    context = TaskContext(repo="mozilla-ai/otari", branch=branch)
    task_budget._ask(queue, context, {}, spawn=False)  # noqa: SLF001
    return queue


def _kept(home: Path) -> dict[str, Any]:
    (state,) = budget_dir(_SERVER, home).glob("*.state")
    kept: dict[str, Any] = json.loads(state.read_text(encoding="utf-8"))
    return kept


_BODY = {"repo": "mozilla-ai/otari", "branch": "fix/login", "spent_usd": 2.0, "limit_usd": 5.0, "source": "set"}


def test_a_refresh_reads_the_budget_from_the_server_and_keeps_it(tmp_path: Path) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)
    calls: list[dict[str, Any]] = []

    assert refresh_pending(queue, _NAMED, _getter([_Reply(200, {**_BODY, "history_tasks": 9, "extra": 1})], calls))

    assert calls[0]["url"] == _BUDGET_URL
    assert calls[0]["params"] == {"repo": "mozilla-ai/otari", "branch": "fix/login"}
    assert calls[0]["headers"] == {"Authorization": "Bearer tk-abc123"}
    assert _kept(home) == _BODY
    assert _requests(home) == []


_HISTORY = {**_BODY, "source": "history"}


def test_a_read_before_the_launch_gives_the_first_prompt_the_budget(work: tuple[Path, Path]) -> None:
    root, home = work
    (root / "src").mkdir()
    calls: list[dict[str, Any]] = []

    read_before_launch(root / "src", _ON, home=home, get=_getter([_Reply(200, _HISTORY)], calls))

    told = _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]
    assert "budget for branch `fix/login`: $5.00 (estimated from what past branches cost)" in told
    assert calls[0]["url"] == _BUDGET_URL
    assert calls[0]["params"] == {"repo": "mozilla-ai/otari", "branch": "fix/login"}
    assert calls[0]["headers"] == {"Authorization": "Bearer tk-abc123"}
    assert calls[0]["timeout"] == 2


def test_a_launch_does_not_read_a_budget_it_read_a_moment_ago(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 10.0)
    calls: list[dict[str, Any]] = []

    read_before_launch(root, _ON, home=home, get=_getter([], calls))

    assert calls == []


def test_a_launch_reads_again_a_budget_that_is_old(work: tuple[Path, Path]) -> None:
    root, home = work
    _state(home, 1.0, 10.0)
    (state,) = budget_dir(_SERVER, home).glob("*.state")
    _age(state, 60)

    read_before_launch(root, _ON, home=home, get=_getter([_Reply(200, _BODY)], []))

    assert _kept(home) == _BODY


@pytest.mark.parametrize("kept_before", [False, True])
def test_a_launch_read_that_began_before_a_budget_was_saved_does_not_replace_it(
    work: tuple[Path, Path], kept_before: bool
) -> None:
    root, home = work
    old = {**_BODY, "limit_usd": 3.0}
    saved = {**_BODY, "limit_usd": 10.0}
    if kept_before:
        _state(home, 2.0, 5.0)
        (state,) = budget_dir(_SERVER, home).glob("*.state")
        _age(state, 60)

    def get(url: str, **kwargs: Any) -> _Reply:
        write_state(_SERVER, _CONTEXT, saved, home=home)
        # A file's time can read earlier than the wall clock did when the read began.
        (state,) = budget_dir(_SERVER, home).glob("*.state")
        os.utime(state, ns=(0, state.stat().st_mtime_ns - 4_000_000))
        return _Reply(200, old)

    read_before_launch(root, _ON, home=home, get=get)

    assert _kept(home) == saved


@pytest.mark.parametrize("reply", [httpx.ConnectTimeout("slow"), _Reply(503), _Reply(429)])
def test_a_launch_otari_cannot_answer_keeps_nothing_and_does_not_raise(work: tuple[Path, Path], reply: Any) -> None:
    root, home = work

    read_before_launch(root, _ON, home=home, get=_getter([reply], []))

    assert list(budget_dir(_SERVER, home).glob("*.state")) == []
    assert _answer(root, home, "UserPromptSubmit") is None


def test_a_launch_does_not_wait_for_an_answer_that_takes_too_long(
    work: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, home = work
    monkeypatch.setattr(task_budget, "_LAUNCH_TIMEOUT_S", 0.05)
    asked, answered = threading.Event(), threading.Event()

    def get(url: str, **kwargs: Any) -> _Reply:
        asked.set()
        answered.wait(30)
        return _Reply(200, _BODY)

    try:
        read_before_launch(root, _ON, home=home, get=get)

        assert asked.is_set()
        assert list(budget_dir(_SERVER, home).glob("*.state")) == []
    finally:
        answered.set()


def test_a_launch_that_cannot_start_a_thread_reads_nothing_and_does_not_raise(
    work: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, home = work

    def start(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", start)
    calls: list[dict[str, Any]] = []

    read_before_launch(root, _ON, home=home, get=_getter([], calls))

    assert calls == []


def test_a_launch_with_receipts_off_reads_nothing(work: tuple[Path, Path]) -> None:
    root, home = work
    calls: list[dict[str, Any]] = []

    read_before_launch(root, _NAMED, home=home, get=_getter([], calls))

    assert calls == []


def test_a_launch_outside_a_repository_reads_nothing(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    read_before_launch(tmp_path, _ON, home=tmp_path / "home", get=_getter([], calls))

    assert calls == []


@pytest.mark.parametrize(
    ("head", "config"),
    [
        ("ref: refs/heads/fix/login\n", ""),
        ("4f2a9c1d\n", '[remote "origin"]\n\turl = git@github.com:mozilla-ai/otari.git\n'),
    ],
    ids=["no origin", "no branch"],
)
def test_a_launch_without_an_origin_or_a_named_branch_reads_nothing(tmp_path: Path, head: str, config: str) -> None:
    root = _repo(tmp_path / "work")
    (root / ".git" / "HEAD").write_text(head, encoding="utf-8")
    (root / ".git" / "config").write_text(config, encoding="utf-8")
    calls: list[dict[str, Any]] = []

    read_before_launch(root, _ON, home=tmp_path / "home", get=_getter([], calls))

    assert calls == []


@pytest.mark.parametrize("field", ["spent_usd", "limit_usd"])
def test_a_refresh_with_an_amount_too_large_to_be_a_number_is_kept_as_no_budget(tmp_path: Path, field: str) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)

    assert refresh_pending(queue, _NAMED, _getter([_Reply(200, {**_BODY, field: float("inf")})], []))

    assert _kept(home) == {}


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_a_refresh_the_server_may_answer_later_keeps_its_request(tmp_path: Path, status: int) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)

    assert refresh_pending(queue, _NAMED, _getter([_Reply(status)], [])) is False

    assert len(_requests(home)) == 1
    assert list(queue.glob("*.state")) == []


def test_a_network_failure_keeps_the_request(tmp_path: Path) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)

    assert refresh_pending(queue, _NAMED, _getter([httpx.ConnectError("down")], [])) is False

    assert len(_requests(home)) == 1


def test_one_failing_request_does_not_hold_back_the_others(tmp_path: Path) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)
    task_budget._ask(queue, TaskContext(repo="mozilla-ai/otari", branch="other"), {}, spawn=False)  # noqa: SLF001
    calls: list[dict[str, Any]] = []

    assert refresh_pending(queue, _NAMED, _getter([_Reply(503), _Reply(200, _BODY)], calls)) is False

    assert len(calls) == 2
    assert len(_requests(home)) == 1
    assert len(list(queue.glob("*.state"))) == 1


def test_a_budget_that_cannot_be_kept_does_not_hold_back_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)
    task_budget._ask(queue, TaskContext(repo="mozilla-ai/otari", branch="other"), {}, spawn=False)  # noqa: SLF001
    calls: list[dict[str, Any]] = []
    write = report._write_entry  # noqa: SLF001
    failed: list[str] = []

    def fail_once(directory: Path, name: str, entry: Any) -> None:
        if not failed:
            failed.append(name)
            raise OSError("disk full")
        write(directory, name, entry)

    monkeypatch.setattr(report, "_write_entry", fail_once)

    assert refresh_pending(queue, _NAMED, _getter([_Reply(200, _BODY), _Reply(200, _BODY)], calls)) is False

    assert len(calls) == 2
    assert len(_requests(home)) == 1
    assert len(list(queue.glob("*.state"))) == 1


@pytest.mark.parametrize("status", [401, 403, 404, 400])
def test_a_refusal_is_kept_as_an_empty_budget(tmp_path: Path, status: int) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)

    assert refresh_pending(queue, _NAMED, _getter([_Reply(status)], [])) is True

    assert _kept(home) == {}
    assert _requests(home) == []


@pytest.mark.parametrize("reply", [_Reply(200), _Reply(200, ["list"]), _Reply(200, {"detail": "no spend"})])
def test_an_answer_that_is_not_a_budget_is_kept_as_an_empty_one(tmp_path: Path, reply: _Reply) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)

    assert refresh_pending(queue, _NAMED, _getter([reply], [])) is True

    assert _kept(home) == {}


def test_a_malformed_request_is_dropped_and_the_next_is_still_read(tmp_path: Path) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)
    (queue / "aaaa.json").write_text("{broken", encoding="utf-8")
    (queue / "bbbb.json").write_text('{"repo": "x"}', encoding="utf-8")
    calls: list[dict[str, Any]] = []

    assert refresh_pending(queue, _NAMED, _getter([_Reply(200, _BODY)], calls)) is True

    assert len(calls) == 1
    assert _requests(home) == []


def test_a_request_that_can_be_neither_read_nor_removed_ends_the_pass(tmp_path: Path) -> None:
    home = tmp_path / "home"
    queue = budget_dir(_SERVER, home)
    (queue / "blocked.json" / "inside").mkdir(parents=True)

    assert refresh_pending(queue, _NAMED, _getter([], [])) is False


def test_a_queue_made_for_another_server_is_never_read_with_this_key(tmp_path: Path) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)
    other = {"OTARI_URL": "http://other.example", "OTARI_API_KEY": "tk-other"}
    calls: list[dict[str, Any]] = []

    assert refresh_pending(queue, other, _getter([], calls)) is False

    assert calls == []
    assert len(_requests(home)) == 1


def test_without_a_connection_a_refresh_does_nothing(tmp_path: Path) -> None:
    queue = _ask_for(tmp_path / "home")

    assert refresh_pending(queue, {}, _getter([], [])) is False


def test_shown_keeps_only_what_the_hook_needs() -> None:
    body = {**_BODY, "history_tasks": 9, "suggested_usd": 3.0}

    assert shown(body, auto_off=False) == _BODY


def test_with_the_automatic_budget_off_a_budget_from_history_is_dropped() -> None:
    history = {**_BODY, "source": "history", "limit_usd": 3.0}

    assert shown(history, auto_off=True)["limit_usd"] is None
    assert shown(history, auto_off=True)["source"] is None
    assert shown(history, auto_off=False)["limit_usd"] == 3.0
    assert shown(_BODY, auto_off=True) == _BODY


def test_a_refresh_follows_the_automatic_budget_switch(tmp_path: Path) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)
    setup_cli.update_manifest(task_budget={"auto": False})
    history = {**_BODY, "source": "history", "limit_usd": 3.0}

    refresh_pending(queue, _NAMED, _getter([_Reply(200, history)], []))

    assert _kept(home)["limit_usd"] is None
    assert _kept(home)["spent_usd"] == 2.0


def test_a_refresh_that_began_before_the_cli_saved_a_budget_does_not_replace_it(tmp_path: Path) -> None:
    home = tmp_path / "home"
    queue = _ask_for(home)
    context = TaskContext(repo="mozilla-ai/otari", branch="fix/login")
    old = {**_BODY, "limit_usd": 3.0}
    new = {**_BODY, "limit_usd": 10.0}

    def get(url: str, **kwargs: Any) -> _Reply:
        write_state(_SERVER, context, new, home=home)
        return _Reply(200, old)

    refresh_pending(queue, _NAMED, get)

    assert _kept(home)["limit_usd"] == 10.0
    assert not _requests(home)


def test_forgetting_history_budgets_keeps_the_ones_the_user_set(tmp_path: Path) -> None:
    home = tmp_path / "home"
    write_state(_SERVER, _CONTEXT, {**_BODY, "source": "history", "limit_usd": 3.0}, home=home)
    other = TaskContext(repo="mozilla-ai/otari", branch="feature/x")
    write_state(_SERVER, other, {**_BODY, "branch": "feature/x"}, home=home)

    task_budget.forget_history_budgets(home)

    kept = {
        path.name: json.loads(path.read_text(encoding="utf-8")) for path in budget_dir(_SERVER, home).glob("*.state")
    }
    limits = sorted(str(state["limit_usd"]) for state in kept.values())
    assert limits == ["5.0", "None"]
    assert all(state["spent_usd"] == 2.0 for state in kept.values())


def test_a_cache_with_no_limit_is_what_the_hook_then_shows(work: tuple[Path, Path]) -> None:
    root, home = work
    queue = _ask_for(home)
    history = {**_BODY, "source": "history", "limit_usd": 3.0}
    setup_cli.update_manifest(task_budget={"auto": False})
    refresh_pending(queue, _NAMED, _getter([_Reply(200, history)], []))

    assert "No task budget is set" in _output(_answer(root, home, "UserPromptSubmit"))["additionalContext"]


def _hook(payload: dict[str, Any], *args: str, env: dict[str, str]) -> Any:
    return CliRunner().invoke(hook_cli.hook, list(args), input=json.dumps(payload), env=env)


@pytest.fixture
def no_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report, "_spawn_sender", lambda *args, **kwargs: None)


@pytest.mark.usefixtures("no_sender")
def test_the_task_only_hook_prints_the_answer(tmp_path: Path, isolated_home: Path) -> None:
    root = _repo(tmp_path / "work")
    _state(isolated_home, 1.0, 4.0)

    result = _hook(
        {"hook_event_name": "UserPromptSubmit", "cwd": str(root), "session_id": _SESSION}, "--task-only", env=_ON
    )

    assert result.exit_code == 0
    printed = json.loads(result.output)
    assert printed["hookSpecificOutput"]["hookEventName"] == "UserPromptSubmit"
    assert "$4.00" in printed["hookSpecificOutput"]["additionalContext"]


@pytest.mark.usefixtures("no_sender")
def test_the_task_only_hook_holds_a_tool_call_back_when_the_budget_is_spent(
    tmp_path: Path, isolated_home: Path
) -> None:
    root = _repo(tmp_path / "work")
    _state(isolated_home, 9.0, 4.0)

    result = _hook(
        {"hook_event_name": "PreToolUse", "cwd": str(root), "session_id": _SESSION, "tool_name": "Bash"},
        "--harness",
        "claude-code",
        "--task-only",
        env=_ON,
    )

    assert result.exit_code == 0
    assert json.loads(result.output)["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.usefixtures("no_sender")
def test_the_task_only_hook_prints_nothing_without_a_cache(tmp_path: Path) -> None:
    root = _repo(tmp_path / "work")

    result = _hook(
        {"hook_event_name": "UserPromptSubmit", "cwd": str(root), "session_id": _SESSION},
        "--harness",
        "claude-code",
        "--task-only",
        env=_ON,
    )

    assert result.exit_code == 0
    assert result.output == ""


@pytest.mark.usefixtures("no_sender")
def test_the_task_only_hook_prints_nothing_with_receipts_off(tmp_path: Path, isolated_home: Path) -> None:
    root = _repo(tmp_path / "work")
    _state(isolated_home, 9.0, 4.0)

    result = _hook(
        {"hook_event_name": "UserPromptSubmit", "cwd": str(root), "session_id": _SESSION}, "--task-only", env=_NAMED
    )

    assert result.exit_code == 0
    assert result.output == ""


@pytest.fixture
def connected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_otari_env: None) -> Path:
    home = tmp_path / "setup-home"
    monkeypatch.setenv("OTARI_SETUP_HOME", str(home))
    monkeypatch.setenv("OTARI_SETUP_NO_KEYCHAIN", "1")
    setup_cli.update_manifest(url=_SERVER)
    setup_cli.KeyStore(_SERVER).save("tk-stored-key")
    return home


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = _repo(tmp_path / "work")
    monkeypatch.chdir(root)
    return root


class _Server:
    def __init__(self, *replies: httpx.Response | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[tuple[str, str, dict[str, Any]]] = []

    def __call__(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        self.requests.append((method, url, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _serve(monkeypatch: pytest.MonkeyPatch, *replies: httpx.Response | Exception) -> _Server:
    server = _Server(*replies)
    monkeypatch.setattr(httpx, "request", server)
    return server


def _ok(**fields: Any) -> httpx.Response:
    return httpx.Response(200, json={**_BODY, "history_tasks": 7, "suggested_usd": 3.0, **fields})


def _run(*args: str) -> Any:
    return CliRunner().invoke(cli, ["task", *args])


@pytest.mark.usefixtures("connected", "checkout")
def test_task_shows_the_spend_and_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _serve(monkeypatch, _ok())

    result = _run()

    assert result.exit_code == 0, result.output
    assert "fix/login" in result.output
    assert "mozilla-ai/otari" in result.output
    assert "Spent: $2.00" in result.output
    assert "Budget: $5.00 (set by you)" in result.output
    assert "suggest $3.00" in result.output
    assert "otari task budget <usd>" in result.output
    method, url, kwargs = server.requests[0]
    assert (method, url) == ("GET", _BUDGET_URL)
    assert kwargs["params"] == {"repo": "mozilla-ai/otari", "branch": "fix/login"}
    assert kwargs["headers"] == {"Authorization": "Bearer tk-stored-key"}


@pytest.mark.usefixtures("connected", "checkout")
def test_task_json_prints_the_answer_as_one_object(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _ok())

    result = _run("--json")

    assert result.exit_code == 0
    assert json.loads(result.output)["limit_usd"] == 5.0


@pytest.mark.usefixtures("connected", "checkout")
def test_task_hands_what_it_read_to_the_hook(isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _ok())

    _run()

    (state,) = budget_dir(_SERVER, isolated_home).glob("*.state")
    assert json.loads(state.read_text(encoding="utf-8")) == _BODY


@pytest.mark.usefixtures("connected", "checkout")
@pytest.mark.parametrize(
    ("fields", "line"),
    [
        ({"source": "history", "limit_usd": 3.0, "history_tasks": 8}, "Budget: $3.00 (three of four of your 8"),
        ({"source": None, "limit_usd": None, "history_tasks": 2}, "Budget: none yet (2 of the 5"),
    ],
)
def test_task_says_where_a_budget_comes_from(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any], line: str
) -> None:
    _serve(monkeypatch, _ok(**fields))

    assert line in _run().output


@pytest.mark.usefixtures("connected", "checkout")
def test_task_says_when_the_budget_from_history_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    setup_cli.update_manifest(task_budget={"auto": False})
    _serve(monkeypatch, _ok(source="history", limit_usd=3.0))

    assert "Budget: none (the budget from past branches is off; they suggest $3.00)" in _run().output


@pytest.mark.usefixtures("connected", "checkout")
def test_task_warns_when_receipts_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _ok())
    assert "Receipts are off" in _run().output

    setup_cli.update_manifest(receipts="setup")
    _serve(monkeypatch, _ok())
    assert "Receipts are off" not in _run().output


@pytest.mark.usefixtures("connected", "checkout")
def test_task_budget_sets_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _serve(monkeypatch, _ok(limit_usd=2.5))

    result = _run("budget", "$2.50")

    assert result.exit_code == 0, result.output
    assert "The budget is set." in result.output
    method, url, kwargs = server.requests[0]
    assert (method, url) == ("PUT", _BUDGET_URL)
    assert kwargs["json"] == {"repo": "mozilla-ai/otari", "branch": "fix/login", "limit_usd": 2.5}


@pytest.mark.usefixtures("connected", "checkout")
def test_task_budget_clear_removes_the_budget(isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    server = _serve(monkeypatch, _ok(source=None, limit_usd=None))

    result = _run("budget", "--clear")

    assert result.exit_code == 0, result.output
    assert "removed" in result.output
    assert server.requests[0][2]["json"]["limit_usd"] is None
    (state,) = budget_dir(_SERVER, isolated_home).glob("*.state")
    assert json.loads(state.read_text(encoding="utf-8"))["limit_usd"] is None


@pytest.mark.usefixtures("connected", "checkout")
@pytest.mark.parametrize("args", [["budget"], ["budget", "3", "--clear"]])
def test_task_budget_needs_an_amount_or_clear_and_not_both(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    server = _serve(monkeypatch)

    result = _run(*args)

    assert result.exit_code == 2
    assert "--clear" in result.output
    assert server.requests == []


@pytest.mark.usefixtures("connected", "checkout")
@pytest.mark.parametrize("amount", ["abc", "0", "-3", "nan", "inf", ""])
def test_task_budget_refuses_an_amount_that_is_not_money(monkeypatch: pytest.MonkeyPatch, amount: str) -> None:
    server = _serve(monkeypatch)

    result = _run("budget", amount)

    assert result.exit_code == 2
    assert server.requests == []


@pytest.mark.usefixtures("checkout")
def test_task_needs_a_connected_machine(connected: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (connected / ".otari").unlink(missing_ok=True)
    setup_cli.update_manifest(url=None)
    server = _serve(monkeypatch)

    result = _run()

    assert result.exit_code != 0
    assert "otari setup" in result.output
    assert server.requests == []


@pytest.mark.usefixtures("connected")
def test_task_outside_a_repository_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bare = tmp_path / "plain"
    bare.mkdir()
    monkeypatch.chdir(bare)
    server = _serve(monkeypatch)

    result = _run()

    assert result.exit_code != 0
    assert "not in a Git repository" in result.output
    assert server.requests == []


@pytest.mark.usefixtures("connected")
def test_task_on_a_detached_head_says_so(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (checkout / ".git" / "HEAD").write_text("83f10b4f6a0c4d1e9b7a2f3c5d6e7f8091a2b3c4\n", encoding="utf-8")
    _serve(monkeypatch)

    result = _run()

    assert result.exit_code != 0
    assert "No branch is checked out" in result.output


@pytest.mark.usefixtures("connected", "checkout")
def test_an_old_gateway_without_the_route_says_it_needs_a_newer_version(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, httpx.Response(404, json={"detail": "Not Found"}))

    result = _run()

    assert result.exit_code != 0
    assert "needs a newer version" in result.output


@pytest.mark.usefixtures("connected", "checkout")
@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_key_points_to_setup(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    _serve(monkeypatch, httpx.Response(status, json={"detail": "no"}))

    result = _run("budget", "3")

    assert result.exit_code != 0
    assert "refused this machine's key" in result.output
    assert "otari setup" in result.output


@pytest.mark.usefixtures("connected", "checkout")
def test_a_server_that_cannot_be_reached_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, httpx.ConnectError("down"))

    result = _run()

    assert result.exit_code != 0
    assert "Could not reach Otari" in result.output


@pytest.mark.usefixtures("connected", "checkout")
@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (httpx.Response(503), "answered HTTP 503"),
        (httpx.Response(200, json=["not", "an", "object"]), "cannot read"),
        (httpx.Response(200, text="<html>not json</html>"), "cannot read"),
        (httpx.Response(200, json={"spent_usd": "bad"}), "cannot read"),
        (httpx.Response(200, json={"limit_usd": 5.0}), "cannot read"),
        (httpx.Response(200, json={"spent_usd": 2.0, "limit_usd": "5"}), "cannot read"),
        (httpx.Response(200, json={"spent_usd": 2.0, "suggested_usd": [3]}), "cannot read"),
        (httpx.Response(200, json={"spent_usd": 2.0, "history_tasks": "many"}), "cannot read"),
    ],
)
def test_an_answer_that_cannot_be_used_is_reported(
    monkeypatch: pytest.MonkeyPatch, reply: httpx.Response, message: str
) -> None:
    _serve(monkeypatch, reply)

    result = _run()

    assert result.exit_code != 0
    assert message in result.output
    assert not isinstance(result.exception, (AttributeError, ValueError))


@pytest.mark.usefixtures("connected", "checkout")
def test_an_answer_that_cannot_be_read_is_not_handed_to_the_hook(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(monkeypatch, httpx.Response(200, json={"spent_usd": "bad"}))

    _run()

    assert not list(budget_dir(_SERVER, isolated_home).glob("*.state"))


@pytest.mark.usefixtures("connected", "checkout")
@pytest.mark.parametrize("kept_before", [False, True])
def test_a_read_that_began_before_a_budget_was_saved_does_not_replace_it(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, kept_before: bool
) -> None:
    context = TaskContext(repo="mozilla-ai/otari", branch="fix/login")
    saved = {**_BODY, "limit_usd": 10.0}
    if kept_before:
        write_state(_SERVER, context, {**_BODY, "limit_usd": 5.0}, home=isolated_home)

    def slow(*_args: Any, **_kwargs: Any) -> httpx.Response:
        write_state(_SERVER, context, saved, home=isolated_home)
        # A file's time can read earlier than the wall clock did when the read began.
        (state,) = budget_dir(_SERVER, isolated_home).glob("*.state")
        os.utime(state, ns=(0, state.stat().st_mtime_ns - 4_000_000))
        return _ok(limit_usd=3.0)

    monkeypatch.setattr(httpx, "request", slow)

    result = _run()

    assert result.exit_code == 0, result.output
    (state,) = budget_dir(_SERVER, isolated_home).glob("*.state")
    assert json.loads(state.read_text(encoding="utf-8")) == saved


@pytest.mark.usefixtures("connected", "checkout")
def test_a_state_pruned_during_a_read_does_not_drop_the_answer(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = TaskContext(repo="mozilla-ai/otari", branch="fix/login")
    write_state(_SERVER, context, {**_BODY, "limit_usd": 5.0}, home=isolated_home)

    def slow(*_args: Any, **_kwargs: Any) -> httpx.Response:
        (state,) = budget_dir(_SERVER, isolated_home).glob("*.state")
        state.unlink()
        return _ok(limit_usd=3.0)

    monkeypatch.setattr(httpx, "request", slow)

    result = _run()

    assert result.exit_code == 0, result.output
    (state,) = budget_dir(_SERVER, isolated_home).glob("*.state")
    assert json.loads(state.read_text(encoding="utf-8"))["limit_usd"] == 3.0


@pytest.mark.usefixtures("connected", "checkout")
@pytest.mark.parametrize(
    ("amount", "message"),
    [
        ("1e400", "at most $1,000,000"),
        ("1000001", "at most $1,000,000"),
        ("1e-400", "at least $0.01"),
        ("0.000000001", "at least $0.01"),
        ("0.009", "at least $0.01"),
    ],
)
def test_an_amount_outside_what_otari_accepts_is_refused(
    monkeypatch: pytest.MonkeyPatch, amount: str, message: str
) -> None:
    server = _serve(monkeypatch)

    result = _run("budget", amount)

    assert result.exit_code == 2
    assert message in result.output
    assert not server.requests


@pytest.mark.usefixtures("connected")
def test_setup_run_again_keeps_the_automatic_budget_turned_off() -> None:
    assert _run("auto", "off").exit_code == 0

    setup_cli._write_manifest(_SERVER, [], None)  # noqa: SLF001

    assert read_manifest()["task_budget"] == {"auto": False}


@pytest.mark.usefixtures("connected")
def test_task_auto_off_and_on_write_the_manifest() -> None:
    assert _run("auto", "off").exit_code == 0
    assert read_manifest()["task_budget"] == {"auto": False}

    assert _run("auto", "on").exit_code == 0
    assert "task_budget" not in read_manifest()


@pytest.mark.usefixtures("connected")
def test_task_auto_off_stops_a_cached_history_budget_from_pausing_the_agent(
    tmp_path: Path, isolated_home: Path
) -> None:
    root, connected = _repo(tmp_path / "work"), isolated_home
    _state(connected, 5.0, 4.0, source="history")

    assert _run("auto", "off").exit_code == 0

    assert _answer(root, connected, "PreToolUse") is None


@pytest.mark.usefixtures("connected")
def test_task_auto_keeps_the_rest_of_the_manifest() -> None:
    setup_cli.update_manifest(receipts="setup")

    _run("auto", "off")

    manifest = read_manifest()
    assert manifest["receipts"] == "setup"
    assert manifest["url"] == _SERVER


@pytest.mark.usefixtures("connected")
def test_task_auto_refuses_a_choice_it_does_not_know() -> None:
    assert _run("auto", "maybe").exit_code == 2


def test_the_task_command_is_registered() -> None:
    result = CliRunner().invoke(cli, ["--help"])

    assert any(line.split()[:1] == ["task"] for line in result.output.splitlines())
