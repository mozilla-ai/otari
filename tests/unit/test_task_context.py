"""`otari hook` reports the repository and branch a session works in, once per change, only when asked to."""

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import otari_agent.hook as hook_cli
import otari_agent.report as report
import otari_agent.setup as setup_cli
import otari_agent.task_context as task_context
from otari_agent.cli import cli
from otari_agent.task_context import TaskContext, read_context, repo_name, report_task, send_pending

pytestmark = pytest.mark.usefixtures("isolated_home", "no_otari_env")

_TASK = {"OTARI_HOOK_REPORT_TASK": "1"}
_NAMED = {"OTARI_URL": "http://localhost:8000/", "OTARI_API_KEY": "tk-abc123"}
_ON = {**_TASK, **_NAMED}
_SERVER = "http://localhost:8000"
_SESSION = "77192d4d-b969-44eb-bb05-e7ca84f6dfab"


def _repo(path: Path, *, branch: str = "fix/login", origin: str | None = "git@github.com:mozilla-ai/otari.git") -> Path:
    git = path / ".git"
    git.mkdir(parents=True)
    (git / "HEAD").write_text(f"ref: refs/heads/{branch}\n", encoding="utf-8")
    config = "[core]\n\tbare = false\n"
    if origin is not None:
        config += f'[remote "origin"]\n\turl = {origin}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n'
    (git / "config").write_text(config + '[branch "main"]\n\tremote = origin\n', encoding="utf-8")
    return path


def _queued(home: Path) -> list[dict[str, Any]]:
    paths = sorted(task_context.default_queue(home).glob("*/*.json"), key=lambda path: path.name)
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def _queue(home: Path, server: str = _SERVER) -> Path:
    return task_context.queue_for(server, home)


def _report(root: Path, home: Path, env: dict[str, str] | None = None, session: Any = _SESSION) -> bool:
    return report_task(
        {"session_id": session}, "claude-code", root, _ON if env is None else env, home=home, spawn=False
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("git@github.com:mozilla-ai/otari.git", "mozilla-ai/otari"),
        ("https://github.com/mozilla-ai/otari.git", "mozilla-ai/otari"),
        ("https://user:token@github.com/mozilla-ai/otari", "mozilla-ai/otari"),
        ("ssh://git@host.example:2222/group/sub/otari.git/", "sub/otari"),
        ("/Users/alice/code/otari", "otari"),
        ("file:///Users/alice/code/otari.git", "otari"),
        ("C:\\Users\\alice\\code\\otari", "otari"),
        ("C:/Users/alice/code/otari.git", "otari"),
        ("../alice/otari", "otari"),
        ("https://github.com/", None),
        ("https://github.com/acme/widget.git?token=abc", "acme/widget"),
        ("https://github.com/acme/widget#frag", "acme/widget"),
        ("https://github.com/acme/widget.git/?a=b#c", "acme/widget"),
    ],
)
def test_a_remote_folds_to_owner_and_name_without_host_credential_or_local_parents(
    url: str, expected: str | None
) -> None:
    assert repo_name(url) == expected


def test_a_repository_reads_as_its_origin_and_branch(tmp_path: Path) -> None:
    assert read_context(_repo(tmp_path / "work")) == TaskContext(repo="mozilla-ai/otari", branch="fix/login")


def test_section_and_variable_names_match_in_any_case(tmp_path: Path) -> None:
    root = _repo(tmp_path / "work", origin=None)
    (root / ".git" / "config").write_text(
        '[REMOTE "origin"]\n\tURL = git@github.com:acme/widget.git\n', encoding="utf-8"
    )

    assert read_context(root) == TaskContext(repo="acme/widget", branch="fix/login")


def test_the_origin_subsection_name_is_case_sensitive(tmp_path: Path) -> None:
    root = _repo(tmp_path / "work", origin=None)
    (root / ".git" / "config").write_text(
        '[remote "ORIGIN"]\n\turl = git@github.com:acme/widget.git\n', encoding="utf-8"
    )

    assert read_context(root) == TaskContext(repo="work", branch="fix/login")


def test_an_origin_set_in_an_included_file_is_found(tmp_path: Path) -> None:
    root = _repo(tmp_path / "work", origin=None)
    (root / ".git" / "extra.cfg").write_text('[remote "origin"]\n\turl = git@github.com:acme/widget.git\n', "utf-8")
    config = root / ".git" / "config"
    config.write_text(config.read_text(encoding="utf-8") + "[include]\n\tpath = extra.cfg\n", encoding="utf-8")

    assert read_context(root) == TaskContext(repo="acme/widget", branch="fix/login")


def test_the_first_origin_url_is_the_one_reported(tmp_path: Path) -> None:
    root = _repo(tmp_path / "work")
    (root / ".git" / "extra.cfg").write_text('[remote "origin"]\n\turl = git@github.com:acme/widget.git\n', "utf-8")
    config = root / ".git" / "config"
    config.write_text(
        config.read_text(encoding="utf-8")
        + '[remote "origin"]\n\turl = https://host.example/backup/mirror.git\n[include]\n\tpath = extra.cfg\n',
        encoding="utf-8",
    )

    assert read_context(root) == TaskContext(repo="mozilla-ai/otari", branch="fix/login")


def test_a_comment_in_the_git_config_is_not_part_of_a_name(tmp_path: Path) -> None:
    root = _repo(tmp_path / "work")
    (root / ".git" / "extra.cfg").write_text(
        '[remote "origin"] ; ours\n\turl = "git@github.com:acme/wid#get.git" # the mirror\n', "utf-8"
    )
    (root / ".git" / "config").write_text("[include] # shared\n\tpath = extra.cfg ; see above\n", encoding="utf-8")

    assert read_context(root) == TaskContext(repo="acme/wid#get", branch="fix/login")


def test_an_include_that_is_missing_or_loops_is_ignored(tmp_path: Path) -> None:
    root = _repo(tmp_path / "work")
    config = root / ".git" / "config"
    config.write_text(
        config.read_text(encoding="utf-8") + "[include]\n\tpath = gone.cfg\n\tpath = config\n", encoding="utf-8"
    )

    assert read_context(root) == TaskContext(repo="mozilla-ai/otari", branch="fix/login")


def test_a_repository_without_an_origin_is_named_for_its_directory(tmp_path: Path) -> None:
    assert read_context(_repo(tmp_path / "scratch", origin=None)) == TaskContext(repo="scratch", branch="fix/login")


def test_a_detached_head_is_no_task(tmp_path: Path) -> None:
    root = _repo(tmp_path / "work")
    (root / ".git" / "HEAD").write_text("83f10b4f6a0c4d1e9b7a2f3c5d6e7f8091a2b3c4\n", encoding="utf-8")

    assert read_context(root) is None


def test_a_linked_worktree_reads_its_own_branch_and_the_main_repository_name(tmp_path: Path) -> None:
    main = _repo(tmp_path / "otari", origin=None)
    linked_git = main / ".git" / "worktrees" / "wt"
    linked_git.mkdir(parents=True)
    (linked_git / "HEAD").write_text("ref: refs/heads/feat/receipts\n", encoding="utf-8")
    (linked_git / "commondir").write_text("../..\n", encoding="utf-8")
    worktree = tmp_path / "elsewhere" / "wt"
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {linked_git}\n", encoding="utf-8")

    assert read_context(worktree) == TaskContext(repo="otari", branch="feat/receipts")


def test_a_session_reports_once_and_again_only_when_its_branch_changes(tmp_path: Path) -> None:
    home, root = tmp_path / "home", _repo(tmp_path / "work")

    assert _report(root, home) is True
    assert _report(root, home) is False
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    assert _report(root, home) is True

    bodies = [entry["body"] for entry in _queued(home)]
    assert [(body["repo"], body["branch"]) for body in bodies] == [
        ("mozilla-ai/otari", "fix/login"),
        ("mozilla-ai/otari", "main"),
    ]
    assert {body["session_id"] for body in bodies} == {_SESSION}
    assert {body["harness"] for body in bodies} == {"claude-code"}
    assert all(body["observed_at"].endswith("+00:00") for body in bodies)


def test_two_sessions_on_one_branch_each_report(tmp_path: Path) -> None:
    home, root = tmp_path / "home", _repo(tmp_path / "work")

    assert _report(root, home, session="one") is True
    assert _report(root, home, session="two") is True


@pytest.mark.parametrize(
    "env",
    [
        _NAMED,
        {**_NAMED, "OTARI_HOOK_REPORT_TASK": "off"},
        {**_ON, "OTARI_HOOK_REPORT": "off"},
    ],
)
def test_nothing_is_reported_unless_it_was_turned_on(tmp_path: Path, env: dict[str, str]) -> None:
    home = tmp_path / "home"

    assert _report(_repo(tmp_path / "work"), home, env=env) is False
    assert not (home / ".otari").exists()


@pytest.mark.parametrize("session", [None, "", 7])
def test_a_payload_without_a_session_reports_nothing(tmp_path: Path, session: Any) -> None:
    assert _report(_repo(tmp_path / "work"), tmp_path / "home", session=session) is False


def test_a_report_that_cannot_be_written_does_not_raise(tmp_path: Path) -> None:
    blocked = tmp_path / "home"
    blocked.write_text("a file where the home directory should be", encoding="utf-8")

    assert _report(_repo(tmp_path / "work"), blocked) is False


def test_a_report_is_delivered_when_the_session_marker_cannot_be_written(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".otari" / "tasks").mkdir(parents=True)
    marker = task_context._state_file(_SESSION, home)  # noqa: SLF001
    marker.mkdir()

    assert _report(_repo(tmp_path / "work"), home) is True
    assert len(_queued(home)) == 1


def test_a_waiting_report_is_retried_without_a_branch_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, root = tmp_path / "home", _repo(tmp_path / "work")
    started: list[Path] = []
    monkeypatch.setattr(report, "_spawn_sender", lambda queue, **kwargs: started.append(queue))
    payload = {"session_id": _SESSION}

    assert report_task(payload, "claude-code", root, _ON, home=home) is True
    assert report_task(payload, "claude-code", root, _ON, home=home) is False
    assert report_task(payload, "claude-code", root, _ON, home=home) is False

    # One for the report, one for the retry; the third call is inside the retry interval.
    assert started == [_queue(home), _queue(home)]
    for path in _queue(home).glob("*.json"):
        path.unlink()
    (_queue(home) / ".retry").unlink()
    assert report_task(payload, "claude-code", root, _ON, home=home) is False
    assert len(started) == 2


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


def _sender(statuses: list[int], calls: list[dict[str, Any]]) -> Any:
    def post(url: str, **kwargs: Any) -> _Response:
        calls.append({"url": url, **kwargs})
        return _Response(statuses.pop(0))

    return post


def test_reports_go_to_the_server_and_key_the_environment_names(tmp_path: Path) -> None:
    home, root = tmp_path / "home", _repo(tmp_path / "work")
    _report(root, home)
    calls: list[dict[str, Any]] = []

    assert send_pending(_queue(home), _NAMED, _sender([200], calls)) is True

    assert calls[0]["url"] == "http://localhost:8000/api/v1/agent-tasks"
    assert calls[0]["headers"] == {"Authorization": "Bearer tk-abc123"}
    assert calls[0]["json"]["branch"] == "fix/login"
    assert _queued(home) == []


@pytest.mark.parametrize("status", [401, 403, 429, 503])
def test_a_report_the_server_may_take_later_stays_queued(tmp_path: Path, status: int) -> None:
    home = tmp_path / "home"
    _report(_repo(tmp_path / "work"), home)

    assert send_pending(_queue(home), _NAMED, _sender([status], [])) is False
    assert len(_queued(home)) == 1


def test_a_report_the_server_refuses_for_good_is_dropped(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _report(_repo(tmp_path / "work"), home)

    assert send_pending(_queue(home), _NAMED, _sender([422], [])) is True
    assert _queued(home) == []


def test_a_report_queued_for_one_server_is_never_sent_to_another(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _report(_repo(tmp_path / "work"), home)
    other = {"OTARI_URL": "http://other.example", "OTARI_API_KEY": "tk-other"}
    _report(_repo(tmp_path / "second", branch="main"), home, env={**_TASK, **other}, session="two")
    calls: list[dict[str, Any]] = []

    assert send_pending(_queue(home), other, _sender([], calls)) is False
    assert send_pending(_queue(home, "http://other.example"), other, _sender([200], calls)) is True

    assert [(call["url"], call["json"]["branch"]) for call in calls] == [
        ("http://other.example/api/v1/agent-tasks", "main")
    ]
    assert [entry["body"]["branch"] for entry in _queued(home)] == ["fix/login"]


@pytest.fixture
def setup_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "setup-home"
    monkeypatch.setenv("OTARI_SETUP_HOME", str(home))
    monkeypatch.setenv("OTARI_SETUP_NO_KEYCHAIN", "1")
    return home


def _connected(url: str = "http://localhost:8000") -> None:
    setup_cli.update_manifest(url=url)
    setup_cli.KeyStore(url).save("tk-stored-key")


def test_without_a_named_server_reports_go_to_the_one_setup_stored(tmp_path: Path, setup_home: Path) -> None:
    _connected()
    home = tmp_path / "home"
    _report(_repo(tmp_path / "work"), home, env=_TASK)
    calls: list[dict[str, Any]] = []

    assert send_pending(_queue(home), {}, _sender([200], calls)) is True

    assert calls[0]["url"] == "http://localhost:8000/api/v1/agent-tasks"
    assert calls[0]["headers"] == {"Authorization": "Bearer tk-stored-key"}


def test_the_stored_key_is_never_sent_to_another_server(tmp_path: Path, setup_home: Path) -> None:
    _connected()
    home = tmp_path / "home"
    _report(_repo(tmp_path / "work"), home, env=_TASK)
    calls: list[dict[str, Any]] = []

    assert send_pending(_queue(home), {"OTARI_URL": "http://other.example"}, _sender([], calls)) is False
    assert calls == []
    assert len(_queued(home)) == 1


def test_with_no_server_at_all_nothing_is_queued(tmp_path: Path, setup_home: Path) -> None:
    home = tmp_path / "home"

    assert _report(_repo(tmp_path / "work"), home, env=_TASK) is False
    assert _queued(home) == []


def _hook(payload: dict[str, Any], *args: str, env: dict[str, str]) -> Any:
    return CliRunner().invoke(hook_cli.hook, list(args), input=json.dumps(payload), env=env)


@pytest.fixture
def no_sender(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(report, "_spawn_sender", lambda *args, **kwargs: None)


@pytest.mark.usefixtures("no_sender")
def test_the_hook_reports_in_a_repository_that_has_no_guardrail(tmp_path: Path, isolated_home: Path) -> None:
    root = _repo(tmp_path / "work")

    result = _hook({"hook_event_name": "PreToolUse", "cwd": str(root), "session_id": _SESSION}, env=_ON)

    assert result.exit_code == 0
    assert result.output == ""
    assert [entry["body"]["branch"] for entry in _queued(isolated_home)] == ["fix/login"]


@pytest.mark.usefixtures("no_sender")
def test_the_task_only_hook_reports_and_reads_no_guardrail(tmp_path: Path, isolated_home: Path) -> None:
    root = _repo(tmp_path / "work")
    (root / ".otari").mkdir()
    (root / ".otari" / "guardrails.yml").write_text("this is: [not a guardrail", encoding="utf-8")

    result = _hook(
        {"hook_event_name": "UserPromptSubmit", "cwd": str(root), "session_id": _SESSION}, "--task-only", env=_ON
    )

    assert result.exit_code == 0
    assert result.output == ""
    assert len(_queued(isolated_home)) == 1


@pytest.mark.usefixtures("no_sender")
def test_the_hook_reports_nothing_by_default(tmp_path: Path, isolated_home: Path) -> None:
    root = _repo(tmp_path / "work")

    _hook({"hook_event_name": "PreToolUse", "cwd": str(root), "session_id": _SESSION}, "--task-only", env=_NAMED)

    assert _queued(isolated_home) == []


def _claude_settings(setup_home: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((setup_home / ".claude" / "otari.json").read_text(encoding="utf-8"))
    return loaded


def test_receipts_on_needs_a_connected_machine(setup_home: Path) -> None:
    result = CliRunner().invoke(cli, ["receipts", "on"])

    assert result.exit_code != 0
    assert "otari setup" in result.output


def test_receipts_on_adds_the_report_to_claude_code_and_off_removes_it(setup_home: Path) -> None:
    _connected()
    settings = setup_home / ".claude" / "otari.json"
    settings.parent.mkdir(parents=True)
    before: dict[str, Any] = {
        "apiKeyHelper": "cat key",
        "env": {"ANTHROPIC_MODEL": "m"},
        "hooks": {"PreToolUse": [{"matcher": "Edit", "hooks": [{"type": "command", "command": "mine"}]}]},
    }
    settings.write_text(json.dumps(before), encoding="utf-8")
    runner = CliRunner()

    assert runner.invoke(cli, ["receipts", "on"]).exit_code == 0
    assert runner.invoke(cli, ["receipts", "on"]).exit_code == 0

    document = _claude_settings(setup_home)
    assert document["env"] == {"ANTHROPIC_MODEL": "m", "OTARI_HOOK_REPORT_TASK": "setup"}
    assert sorted(document["hooks"]) == ["PostToolUse", "PostToolUseFailure", "PreToolUse", "UserPromptSubmit"]
    assert document["hooks"]["PostToolUseFailure"] == document["hooks"]["PostToolUse"]
    (ours,) = document["hooks"]["PostToolUse"]
    assert ours["hooks"][0]["command"].endswith("hook --harness claude-code --task-only")
    for event in ("UserPromptSubmit", "PostToolUse", "PostToolUseFailure"):
        assert "matcher" not in document["hooks"][event][0]
    assert document["hooks"]["PreToolUse"] == [*before["hooks"]["PreToolUse"], ours]
    assert setup_cli.receipts_on() is True
    assert "Receipts are on." in runner.invoke(cli, ["receipts", "status"]).output

    assert runner.invoke(cli, ["receipts", "off"]).exit_code == 0

    assert _claude_settings(setup_home) == before
    assert setup_cli.receipts_on() is False


def test_receipts_off_takes_only_its_own_handler_out_of_a_shared_group(setup_home: Path) -> None:
    _connected()
    settings = setup_home / ".claude" / "otari.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"env": {}}), encoding="utf-8")
    runner = CliRunner()
    runner.invoke(cli, ["receipts", "on"])
    document = _claude_settings(setup_home)
    theirs = [{"type": "command", "command": "notify --task-only"}, {"type": "command", "command": "otari hook"}]
    document["hooks"]["PostToolUse"][0]["hooks"] += theirs
    # Where an earlier build registered the report.
    document["hooks"]["PreToolUse"] = [{"matcher": "Bash", "hooks": [document["hooks"]["PostToolUse"][0]["hooks"][0]]}]
    settings.write_text(json.dumps(document), encoding="utf-8")

    assert runner.invoke(cli, ["receipts", "off"]).exit_code == 0

    assert _claude_settings(setup_home)["hooks"] == {"PostToolUse": [{"hooks": theirs}]}


def test_receipts_off_again_repairs_settings_an_earlier_run_left_reporting(setup_home: Path) -> None:
    _connected()
    settings = setup_home / ".claude" / "otari.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"env": {}}), encoding="utf-8")
    runner = CliRunner()
    runner.invoke(cli, ["receipts", "on"])
    setup_cli.update_manifest(receipts=None)

    result = runner.invoke(cli, ["receipts", "off"])

    assert result.exit_code == 0
    assert "Receipts are not on." in result.output
    assert _claude_settings(setup_home) == {"env": {}}


def test_receipts_off_stops_a_session_that_is_already_running(tmp_path: Path, setup_home: Path) -> None:
    _connected()
    runner = CliRunner()
    runner.invoke(cli, ["receipts", "on"])
    home, root = tmp_path / "home", _repo(tmp_path / "work")
    # What the session inherited when it started, which turning receipts off cannot take back.
    inherited = {**_NAMED, "OTARI_HOOK_REPORT_TASK": "setup"}
    assert _report(root, home, env=inherited) is True

    runner.invoke(cli, ["receipts", "off"])
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    assert _report(root, home, env=inherited) is False
    assert [entry["body"]["branch"] for entry in _queued(home)] == ["fix/login"]
    # A value someone exported is their own choice and stays on.
    assert _report(root, home, env=_ON, session="other") is True


def test_receipts_on_before_claude_code_is_set_up_is_remembered(setup_home: Path) -> None:
    _connected()

    assert CliRunner().invoke(cli, ["receipts", "on"]).exit_code == 0

    assert setup_cli.receipts_on() is True
    assert not (setup_home / ".claude" / "otari.json").exists()
    store = setup_cli.KeyStore("http://localhost:8000")
    setup_cli._configure_claude_code("http://localhost:8000", store, ["anthropic/claude-sonnet-4-6"])  # noqa: SLF001
    assert _claude_settings(setup_home)["env"]["OTARI_HOOK_REPORT_TASK"] == "setup"


def test_a_later_setup_keeps_receipts_on(setup_home: Path) -> None:
    _connected()
    CliRunner().invoke(cli, ["receipts", "on"])

    setup_cli._write_manifest("http://localhost:8000", [], "m")  # noqa: SLF001

    assert setup_cli.receipts_on() is True
