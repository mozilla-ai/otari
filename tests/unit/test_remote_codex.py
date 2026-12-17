"""The Codex adapter, run by the runner against a stand-in that speaks Codex's app-server records.

Every event is checked against the gateway's own contract and lifecycle.
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import click
import pytest
from pydantic import TypeAdapter

from gateway.models.remote import RemoteEventType, RemoteSessionState
from gateway.schemas.remote import RemoteEvent
from gateway.services.remote import next_session_state
from otari_agent import setup
from otari_agent._common import SetupError
from otari_agent.remote import codex as codex_module
from otari_agent.remote import commands, contract
from otari_agent.remote.codex import CodexAdapter
from otari_agent.remote.projects import Project
from otari_agent.remote.runner import Runner

_EVENT: TypeAdapter[RemoteEvent] = TypeAdapter(RemoteEvent)
_FAKE_CODEX = [sys.executable, "-I", str(Path(__file__).with_name("fake_codex.py"))]
_TIMEOUT = 10.0


class _Recorder:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, session_id: str, event: dict[str, Any]) -> None:
        self.events.append(event)

    @property
    def types(self) -> list[str]:
        return [event["type"] for event in self.events if event["type"] != contract.AGENT_MESSAGE_DELTA]

    def of(self, event_type: str) -> list[dict[str, Any]]:
        return [event for event in self.events if event["type"] == event_type]

    def answer(self) -> str:
        return str(self.of(contract.AGENT_MESSAGE)[-1]["payload"]["text"])

    def replay(self) -> RemoteSessionState:
        state = RemoteSessionState.CREATED
        for sequence, event in enumerate(self.events, start=2):
            _EVENT.validate_python({**event, "schema_version": 1, "session_id": "rs_cx", "sequence": sequence})
            state = next_session_state(state, RemoteEventType(event["type"]))
        return state


@pytest.fixture
def project(tmp_path: Path) -> Project:
    (tmp_path / "work").mkdir()
    return Project("demo", tmp_path / "work")


async def _started(
    project: Project,
    tmp_path: Path,
    *,
    model: str | None = None,
    mode: str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[Runner, _Recorder]:
    recorder = _Recorder()
    adapter = CodexAdapter(command=_FAKE_CODEX, home=tmp_path / "codex-home", env=env)
    runner = Runner({project.id: project}, [adapter], recorder)
    await runner.create_session("rs_cx", project_id="demo", agent="codex", model=model, mode=mode)
    return runner, recorder


async def _turn(runner: Runner, text: str) -> None:
    await runner.send_message("rs_cx", command_id="cmd_client_0001", text=text)
    await runner.wait_idle("rs_cx", _TIMEOUT)


async def _asked(recorder: _Recorder) -> dict[str, Any]:
    async with asyncio.timeout(_TIMEOUT):
        while not recorder.of(contract.APPROVAL_REQUESTED):
            await asyncio.sleep(0.01)
    return recorder.of(contract.APPROVAL_REQUESTED)[-1]


@pytest.mark.asyncio
async def test_a_turn_streams_its_answer_and_leaves_the_session_ready(project: Project, tmp_path: Path) -> None:
    runner, recorder = await _started(project, tmp_path)

    await _turn(runner, "hello there")

    assert recorder.types == ["session.ready", "turn.started", "agent.message", "turn.completed"]
    deltas = "".join(event["payload"]["text"] for event in recorder.of(contract.AGENT_MESSAGE_DELTA))
    assert deltas.strip() == recorder.answer() == "You said: hello there"
    assert {event["payload"]["message_id"] for event in recorder.of(contract.AGENT_MESSAGE_DELTA)} == {
        recorder.of(contract.AGENT_MESSAGE)[0]["payload"]["message_id"]
    }
    assert recorder.replay() is RemoteSessionState.READY
    await runner.shutdown()


@pytest.mark.asyncio
async def test_codex_runs_in_its_otari_home_asking_before_each_command_in_a_project_sandbox(
    project: Project, tmp_path: Path
) -> None:
    runner, recorder = await _started(project, tmp_path)

    await _turn(runner, "home")
    await _turn(runner, "settings")

    home, *arguments = recorder.of(contract.AGENT_MESSAGE)[0]["payload"]["text"].split(" ")
    assert (home, arguments) == (str(tmp_path / "codex-home"), ["app-server"])
    assert json.loads(recorder.answer()) == {
        "approvalPolicy": "untrusted",
        "cwd": str(project.path),
        "modelProvider": "otari",
        "sandbox": "workspace-write",
    }
    await runner.shutdown()


@pytest.mark.asyncio
async def test_a_codex_on_another_provider_never_starts(project: Project, tmp_path: Path) -> None:
    runner, recorder = await _started(project, tmp_path, env={"FAKE_CODEX_PROVIDER": "openai"})

    assert [(event["type"], event["payload"]) for event in recorder.events] == [
        ("session.failed", {"error": "agent_start_failed"})
    ]
    await runner.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "tool", "summary", "approved", "answer"),
    [
        ("change:rm -rf build", "shell", "rm -rf build", True, "ran rm -rf build"),
        ("change:rm -rf build", "shell", "rm -rf build", False, "blocked"),
        ("edit:notes.md", "edit", "notes.md", True, "wrote notes.md"),
        ("edit:notes.md", "edit", "notes.md", False, "blocked"),
    ],
)
async def test_a_command_or_file_change_waits_for_its_user(
    project: Project, tmp_path: Path, text: str, tool: str, summary: str, approved: bool, answer: str
) -> None:
    runner, recorder = await _started(project, tmp_path)
    await runner.send_message("rs_cx", command_id="cmd_client_0001", text=text)
    asked = await _asked(recorder)

    await runner.decide("rs_cx", asked["payload"]["approval_id"], approved=approved)
    await runner.wait_idle("rs_cx", _TIMEOUT)

    assert (asked["payload"]["tool"], asked["payload"]["summary"]) == (tool, summary)
    [started] = recorder.of(contract.TOOL_STARTED)
    assert (started["payload"]["tool"], started["payload"]["summary"]) == (tool, summary)
    [completed] = recorder.of(contract.TOOL_COMPLETED)
    assert completed["payload"] == {"call_id": started["payload"]["call_id"], "is_error": not approved}
    assert recorder.answer() == answer
    assert recorder.replay() is RemoteSessionState.READY
    await runner.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "answer"), [("auto", "ran rm -rf build"), ("plan", "blocked")])
async def test_the_mode_answers_codex_without_asking(project: Project, tmp_path: Path, mode: str, answer: str) -> None:
    runner, recorder = await _started(project, tmp_path, mode=mode)

    await _turn(runner, "change:rm -rf build")

    assert not recorder.of(contract.APPROVAL_REQUESTED)
    assert recorder.answer() == answer
    await runner.shutdown()


@pytest.mark.asyncio
async def test_requests_no_client_can_answer_are_refused(project: Project, tmp_path: Path) -> None:
    runner, recorder = await _started(project, tmp_path)

    await _turn(runner, "ask")

    replies = json.loads(recorder.answer())
    assert replies["item/permissions/requestApproval"]["result"] == {"permissions": {}}
    assert replies["item/tool/requestUserInput"]["result"] == {"answers": {}}
    assert replies["mcpServer/elicitation/request"]["result"] == {"action": "decline"}
    assert "result" not in replies["account/chatgptAuthTokens/refresh"]
    assert replies["account/chatgptAuthTokens/refresh"]["error"]["code"] == -32601
    assert not recorder.of(contract.APPROVAL_REQUESTED)
    await runner.shutdown()


@pytest.mark.asyncio
async def test_an_interrupted_turn_ends_and_the_next_one_runs(project: Project, tmp_path: Path) -> None:
    runner, recorder = await _started(project, tmp_path)
    await runner.send_message("rs_cx", command_id="cmd_client_0001", text="slow")
    async with asyncio.timeout(_TIMEOUT):
        while not recorder.of(contract.AGENT_MESSAGE_DELTA):
            await asyncio.sleep(0.01)

    await runner.interrupt("rs_cx")
    await runner.wait_idle("rs_cx", _TIMEOUT)
    await _turn(runner, "again")

    assert recorder.types[-4:] == ["turn.interrupted", "turn.started", "agent.message", "turn.completed"]
    assert recorder.replay() is RemoteSessionState.READY
    await runner.shutdown()


@pytest.mark.asyncio
async def test_a_provider_error_fails_the_turn(project: Project, tmp_path: Path) -> None:
    runner, recorder = await _started(project, tmp_path)

    await _turn(runner, "fail")

    assert recorder.of(contract.TURN_FAILED)[0]["payload"] == {"error": "agent_error"}
    assert recorder.replay() is RemoteSessionState.READY
    await runner.shutdown()


@pytest.mark.asyncio
async def test_codex_exiting_mid_turn_fails_the_turn_and_the_session(project: Project, tmp_path: Path) -> None:
    runner, recorder = await _started(project, tmp_path)

    await _turn(runner, "exit")

    assert recorder.types[-2:] == ["turn.failed", "session.failed"]
    assert recorder.replay() is RemoteSessionState.FAILED
    await runner.close("rs_cx")


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "error"), [("--help", "model_refused"), ("refuse", "agent_start_failed")])
async def test_a_model_codex_cannot_take_fails_the_session(
    project: Project, tmp_path: Path, model: str, error: str
) -> None:
    runner, recorder = await _started(project, tmp_path, model=model)

    assert [(event["type"], event["payload"]) for event in recorder.events] == [("session.failed", {"error": error})]
    await runner.shutdown()


@pytest.mark.asyncio
async def test_a_codex_that_never_answers_fails_to_start(
    project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(codex_module, "READY_TIMEOUT_S", 0.5)
    recorder = _Recorder()
    silent = CodexAdapter(command=[sys.executable, "-I", "-c", "import time; time.sleep(30)"], home=tmp_path)
    runner = Runner({project.id: project}, [silent], recorder)

    await runner.create_session("rs_cx", project_id="demo", agent="codex", model=None)

    assert [(event["type"], event["payload"]) for event in recorder.events] == [
        ("session.failed", {"error": "agent_start_failed"})
    ]


def test_codex_is_offered_with_the_home_otari_setup_made(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/opt/bin/codex")
    monkeypatch.setattr("otari_agent.setup.codex_remote_home", lambda: tmp_path / "codex-remote")

    adapter = commands._codex_adapter()

    assert adapter.label == "Codex on Otari"
    assert adapter._command == ["/opt/bin/codex"]
    assert adapter._env == {"CODEX_HOME": str(tmp_path / "codex-remote")}


@pytest.mark.parametrize(("installed", "message"), [(True, "not set up for Otari"), (False, "codex is not installed")])
def test_codex_is_not_offered_without_otari(monkeypatch: pytest.MonkeyPatch, installed: bool, message: str) -> None:
    def not_set_up() -> Path:
        raise SetupError("Codex is not set up for Otari on this machine. Run: otari setup", reason="not_set_up")

    monkeypatch.setattr("shutil.which", lambda name: "/opt/bin/codex" if installed else None)
    monkeypatch.setattr("otari_agent.setup.codex_remote_home", not_set_up)

    with pytest.raises(click.ClickException, match=message):
        commands._codex_adapter()


def test_the_remote_codex_home_holds_only_the_otari_profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OTARI_SETUP_HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / ".codex"))
    monkeypatch.setattr(setup, "_connection", lambda: ({"url": "https://gw.test"}, "tk-machine"))
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex" / "auth.json").write_text('{"tokens": "the user\'s own login"}')

    with pytest.raises(SetupError, match="not set up"):
        setup.codex_remote_home()
    (tmp_path / ".codex" / "otari.config.toml").write_text('model_provider = "otari"\n')
    home = setup.codex_remote_home()

    assert sorted(path.name for path in home.iterdir()) == ["config.toml"]
    assert (home / "config.toml").read_text() == 'model_provider = "otari"\n'
    assert (home / "config.toml").stat().st_mode & 0o077 == 0
