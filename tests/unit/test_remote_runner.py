"""The Otari Remote runner, driven against the fake agent as a real process.

Every event the runner emits is checked against the gateway's own contract and lifecycle, which the
runner cannot import.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from pydantic import TypeAdapter

from gateway.models.remote import RemoteEventType, RemoteSessionState
from gateway.schemas.remote import RemoteEvent
from gateway.services.remote import next_session_state
from otari_agent.cli import cli as otari
from otari_agent.remote import contract
from otari_agent.remote.fake import FakeAdapter
from otari_agent.remote.process import JsonlProcess
from otari_agent.remote.projects import Project, ProjectError, load_projects
from otari_agent.remote.runner import Runner, RunnerError

_EVENT: TypeAdapter[RemoteEvent] = TypeAdapter(RemoteEvent)
_TIMEOUT = 10.0


class _Recorder:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def __call__(self, session_id: str, event: dict[str, Any]) -> None:
        assert session_id == "rs_test"
        self.events.append(event)

    @property
    def types(self) -> list[str]:
        return [event["type"] for event in self.events]

    def replay(self) -> RemoteSessionState:
        """Each event as the gateway would record it after ``session.created``, folded to a state."""
        state = RemoteSessionState.CREATED
        for sequence, event in enumerate(self.events, start=2):
            _EVENT.validate_python({**event, "schema_version": 1, "session_id": "rs_test", "sequence": sequence})
            state = next_session_state(state, RemoteEventType(event["type"]))
        return state


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project("demo", tmp_path)


def _runner(project: Project, recorder: _Recorder, *, delay: float = 0.0) -> Runner:
    return Runner({project.id: project}, [FakeAdapter(delay=delay)], recorder)


async def _turn(runner: Runner, text: str) -> None:
    await runner.send_message("rs_test", command_id="cmd_client_0001", text=text)
    await runner.wait_idle("rs_test", _TIMEOUT)


def test_the_runner_speaks_every_event_the_gateway_takes_from_a_runner() -> None:
    gateway_only = {RemoteEventType.SESSION_CREATED, RemoteEventType.SESSION_RUNNER_LOST}

    assert contract.RUNNER_EVENT_TYPES == {event.value for event in set(RemoteEventType) - gateway_only}


@pytest.mark.asyncio
async def test_a_turn_with_a_tool_replays_to_a_ready_session(project: Project) -> None:
    recorder = _Recorder()
    runner = _runner(project, recorder)
    await runner.create_session("rs_test", project_id="demo", agent="fake", model=None)

    await _turn(runner, "tool: make test")
    await _turn(runner, "and again")

    assert recorder.replay() is RemoteSessionState.READY
    assert recorder.types[:4] == ["session.ready", "turn.started", "tool.started", "tool.completed"]
    assert recorder.types.count("turn.completed") == 2
    [first_answer, _] = [event for event in recorder.events if event["type"] == "agent.message"]
    assert first_answer["payload"]["text"] == "You said: tool: make test"
    await runner.close("rs_test")
    assert recorder.replay() is RemoteSessionState.CLOSED


@pytest.mark.asyncio
async def test_an_interrupted_turn_leaves_the_session_ready_for_the_next(project: Project) -> None:
    recorder = _Recorder()
    runner = _runner(project, recorder, delay=0.05)
    await runner.create_session("rs_test", project_id="demo", agent="fake", model=None)

    await runner.send_message("rs_test", command_id="cmd_client_0001", text="one two three four five six seven")
    await asyncio.sleep(0.12)
    await runner.interrupt("rs_test")
    await runner.wait_idle("rs_test", _TIMEOUT)
    await _turn(runner, "next")

    assert "turn.interrupted" in recorder.types
    assert recorder.types[-1] == "turn.completed"
    assert recorder.replay() is RemoteSessionState.READY
    await runner.shutdown()


@pytest.mark.asyncio
async def test_a_second_message_during_a_turn_is_refused(project: Project) -> None:
    recorder = _Recorder()
    runner = _runner(project, recorder, delay=0.05)
    await runner.create_session("rs_test", project_id="demo", agent="fake", model=None)
    await runner.send_message("rs_test", command_id="cmd_client_0001", text="one two three four")

    with pytest.raises(RunnerError) as refused:
        await runner.send_message("rs_test", command_id="cmd_client_0002", text="too soon")

    assert refused.value.code == "session_busy"
    assert recorder.types.count("turn.started") == 1
    await runner.shutdown()


@pytest.mark.asyncio
async def test_an_agent_that_exits_fails_its_turn_and_its_session(project: Project) -> None:
    recorder = _Recorder()
    runner = _runner(project, recorder)
    await runner.create_session("rs_test", project_id="demo", agent="fake", model=None)

    await _turn(runner, "crash")

    assert recorder.types[-2:] == ["turn.failed", "session.failed"]
    assert recorder.events[-1]["payload"] == {"error": "agent_exited"}
    assert recorder.replay() is RemoteSessionState.FAILED
    with pytest.raises(RunnerError, match="not running"):
        await runner.send_message("rs_test", command_id="cmd_client_0002", text="hello?")
    await runner.close("rs_test")
    assert recorder.replay() is RemoteSessionState.CLOSED


@pytest.mark.asyncio
async def test_a_repeated_create_starts_no_second_agent(project: Project) -> None:
    recorder = _Recorder()
    runner = _runner(project, recorder)

    await runner.create_session("rs_test", project_id="demo", agent="fake", model=None)
    await runner.create_session("rs_test", project_id="demo", agent="fake", model=None)

    assert recorder.types == ["session.ready"]
    await runner.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("project_id", "agent", "code"), [("elsewhere", "fake", "unknown_project"), ("demo", "pi", "unknown_agent")]
)
async def test_an_unknown_project_or_agent_starts_nothing(
    project: Project, project_id: str, agent: str, code: str
) -> None:
    recorder = _Recorder()
    runner = _runner(project, recorder)

    with pytest.raises(RunnerError) as refused:
        await runner.create_session("rs_test", project_id=project_id, agent=agent, model=None)

    assert refused.value.code == code
    assert recorder.events == []


def test_the_runner_advertises_project_ids_and_never_their_paths(project: Project) -> None:
    runner = _runner(project, _Recorder())

    assert runner.advertised_projects() == [{"project_id": "demo"}]
    assert str(project.path) not in json.dumps(runner.advertised_agents() + runner.advertised_projects())


def test_projects_are_resolved_to_their_real_directory(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    config = tmp_path / "remote.yml"
    config.write_text(f"projects:\n  app: {tmp_path / 'link'}\n")

    assert load_projects(config) == {"app": Project("app", real.resolve())}


@pytest.mark.parametrize(
    "entry",
    ["'../up': /tmp", "app: /nonexistent/otari-remote-test", "app: ''", "app: [1, 2]"],
    ids=["bad_id", "missing_directory", "empty_path", "not_a_path"],
)
def test_a_bad_project_entry_is_refused(tmp_path: Path, entry: str) -> None:
    config = tmp_path / "remote.yml"
    config.write_text(f"projects:\n  {entry}\n")

    with pytest.raises(ProjectError):
        load_projects(config)


def test_a_file_is_not_a_project(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hi")
    config = tmp_path / "remote.yml"
    config.write_text(f"projects:\n  app: {tmp_path / 'notes.txt'}\n")

    with pytest.raises(ProjectError, match="not a directory"):
        load_projects(config)


@pytest.mark.asyncio
async def test_lines_that_are_not_json_objects_are_skipped(tmp_path: Path) -> None:
    script = "print('not json'); print('[1]'); print('{\"ok\": true}')"
    process = await JsonlProcess.start([sys.executable, "-I", "-c", script], cwd=tmp_path)

    seen = [message async for message in process.messages()]
    await process.stop()

    assert seen == [{"ok": True}]
    assert process.skipped_lines == 2


@pytest.mark.asyncio
async def test_the_agent_sees_given_variables_and_not_the_runners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTARI_API_KEY", "not-for-the-agent")
    script = "import json, os; print(json.dumps({'names': sorted(os.environ)}))"
    process = await JsonlProcess.start([sys.executable, "-I", "-c", script], cwd=tmp_path, env={"GIVEN": "1"})

    [message] = [message async for message in process.messages()]
    await process.stop()

    assert "GIVEN" in message["names"]
    assert "OTARI_API_KEY" not in message["names"]


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="process groups are POSIX")
@pytest.mark.asyncio
async def test_an_agent_that_ignores_stop_is_killed(tmp_path: Path) -> None:
    script = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('{}', flush=True); time.sleep(60)"
    )
    process = await JsonlProcess.start([sys.executable, "-I", "-c", script], cwd=tmp_path)
    await anext(process.messages())

    returncode = await process.stop(grace=0.2)

    assert returncode < 0


def test_otari_runner_try_runs_a_turn_with_no_gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_SETUP_HOME", str(tmp_path))
    (tmp_path / "work").mkdir()
    (tmp_path / ".config" / "otari").mkdir(parents=True)
    (tmp_path / ".config" / "otari" / "remote.yml").write_text(f"projects:\n  demo: {tmp_path / 'work'}\n")

    result = CliRunner().invoke(otari, ["runner", "try", "demo", "hello there", "--json"])

    assert result.exit_code == 0, result.output
    events = [json.loads(line) for line in result.output.splitlines()]
    assert [event["type"] for event in events] == [
        "session.ready",
        "turn.started",
        "agent.message.delta",
        "agent.message.delta",
        "agent.message.delta",
        "agent.message.delta",
        "agent.message",
        "turn.completed",
        "session.closed",
    ]
