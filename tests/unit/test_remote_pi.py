"""The Pi adapter, run by the runner against a stand-in that speaks Pi's RPC records.

Every event is checked against the gateway's own contract and lifecycle.
"""

import asyncio
import sys
from pathlib import Path
from typing import Any

import click
import pytest
from pydantic import TypeAdapter

from gateway.models.remote import RemoteEventType, RemoteSessionState
from gateway.schemas.remote import MAX_SUMMARY_CHARS, MAX_TEXT_CHARS, RemoteEvent
from gateway.services.remote import next_session_state
from otari_agent._common import SetupError
from otari_agent.remote import commands, contract
from otari_agent.remote import pi as pi_module
from otari_agent.remote.pi import PiAdapter
from otari_agent.remote.projects import Project
from otari_agent.remote.runner import Runner

_EVENT: TypeAdapter[RemoteEvent] = TypeAdapter(RemoteEvent)
_FAKE_PI = [sys.executable, "-I", str(Path(__file__).with_name("fake_pi.py"))]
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

    def replay(self) -> RemoteSessionState:
        state = RemoteSessionState.CREATED
        for sequence, event in enumerate(self.events, start=2):
            _EVENT.validate_python({**event, "schema_version": 1, "session_id": "rs_pi", "sequence": sequence})
            state = next_session_state(state, RemoteEventType(event["type"]))
        return state


@pytest.fixture
def project(tmp_path: Path) -> Project:
    return Project("demo", tmp_path)


async def _started(project: Project, *, model: str | None = None, mode: str | None = None) -> tuple[Runner, _Recorder]:
    recorder = _Recorder()
    runner = Runner({project.id: project}, [PiAdapter(command=_FAKE_PI)], recorder)
    await runner.create_session("rs_pi", project_id="demo", agent="pi", model=model, mode=mode)
    return runner, recorder


async def _turn(runner: Runner, text: str) -> None:
    await runner.send_message("rs_pi", command_id="cmd_client_0001", text=text)
    await runner.wait_idle("rs_pi", _TIMEOUT)


def test_the_runner_keeps_the_gateways_payload_limits() -> None:
    assert (contract.MAX_TEXT_CHARS, contract.MAX_SUMMARY_CHARS) == (MAX_TEXT_CHARS, MAX_SUMMARY_CHARS)


@pytest.mark.asyncio
async def test_a_turn_with_a_tool_streams_its_answer_and_leaves_the_session_ready(project: Project) -> None:
    runner, recorder = await _started(project)

    await _turn(runner, "tool:src/app.py")

    assert recorder.events[0]["payload"] == {"native_session_id": "pi-session-1"}
    assert recorder.types == [
        "session.ready",
        "turn.started",
        "tool.started",
        "tool.completed",
        "agent.message",
        "turn.completed",
    ]
    [started], [completed] = recorder.of("tool.started"), recorder.of("tool.completed")
    assert (started["payload"]["tool"], started["payload"]["summary"]) == ("read", "src/app.py")
    assert started["payload"]["call_id"] == completed["payload"]["call_id"]
    assert contract.IDENTIFIER.fullmatch(started["payload"]["call_id"])
    [answer] = recorder.of("agent.message")
    deltas = recorder.of("agent.message.delta")
    assert answer["payload"]["text"] == "I read src/app.py."
    assert {delta["payload"]["message_id"] for delta in deltas} == {answer["payload"]["message_id"]}
    assert "".join(delta["payload"]["text"] for delta in deltas).strip() == "I read src/app.py."
    assert recorder.replay() is RemoteSessionState.READY
    await runner.shutdown()


@pytest.mark.asyncio
async def test_an_interrupted_answer_keeps_what_was_written_and_the_next_turn_runs(project: Project) -> None:
    runner, recorder = await _started(project)

    await runner.send_message("rs_pi", command_id="cmd_client_0001", text="slow")
    await asyncio.sleep(0.2)
    await runner.interrupt("rs_pi")
    await runner.wait_idle("rs_pi", _TIMEOUT)
    await _turn(runner, "next")

    assert recorder.types[2:] == [
        "agent.message",
        "turn.interrupted",
        "turn.started",
        "agent.message",
        "turn.completed",
    ]
    assert recorder.of("agent.message")[0]["payload"]["text"].startswith("word")
    assert recorder.replay() is RemoteSessionState.READY
    await runner.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "model", "ending"),
    [
        ("error", None, ("turn.failed", {"error": "agent_error"})),
        ("hello", "refuse", ("turn.failed", {"error": "prompt_refused"})),
        ("/handled", None, ("turn.completed", {})),
    ],
)
async def test_how_a_turn_ends_follows_what_pi_reported(
    project: Project, text: str, model: str | None, ending: tuple[str, dict[str, Any]]
) -> None:
    runner, recorder = await _started(project, model=model)

    await _turn(runner, text)

    assert (recorder.events[-1]["type"], recorder.events[-1]["payload"]) == ending
    assert recorder.replay() is RemoteSessionState.READY
    await runner.shutdown()


@pytest.mark.asyncio
async def test_a_dialog_from_an_extension_is_declined_rather_than_left_waiting(project: Project) -> None:
    runner, recorder = await _started(project)

    await _turn(runner, "dialog")

    assert recorder.of("agent.message")[0]["payload"]["text"] == "declined"
    await runner.shutdown()


@pytest.mark.asyncio
async def test_pi_runs_with_otaris_gate_extension(project: Project) -> None:
    runner, recorder = await _started(project)

    await _turn(runner, "extensions")

    [answer] = recorder.of("agent.message")
    assert answer["payload"]["text"] == str(pi_module.GATE_EXTENSION)
    assert pi_module.GATE_EXTENSION.is_file()
    await runner.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("approved", "answer"), [(True, "ran rm -rf build"), (False, "blocked")])
async def test_a_call_the_gate_holds_waits_for_its_user(project: Project, approved: bool, answer: str) -> None:
    runner, recorder = await _started(project)
    await runner.send_message("rs_pi", command_id="cmd_client_0001", text="change:rm -rf build")
    async with asyncio.timeout(_TIMEOUT):
        while not recorder.of("approval.requested"):
            await asyncio.sleep(0.01)
    [asked] = recorder.of("approval.requested")

    await runner.decide("rs_pi", asked["payload"]["approval_id"], approved=approved)
    await runner.wait_idle("rs_pi", _TIMEOUT)

    assert (asked["payload"]["tool"], asked["payload"]["summary"]) == ("bash", "rm -rf build")
    assert bool(recorder.of("tool.started")) is approved
    assert recorder.of("agent.message")[0]["payload"]["text"] == answer
    assert recorder.replay() is RemoteSessionState.READY
    await runner.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "answer"), [("auto", "ran rm -rf build"), ("plan", "blocked")])
async def test_the_mode_answers_the_gate_without_asking(project: Project, mode: str, answer: str) -> None:
    runner, recorder = await _started(project, mode=mode)

    await _turn(runner, "change:rm -rf build")

    assert not recorder.of("approval.requested")
    assert recorder.of("agent.message")[0]["payload"]["text"] == answer
    await runner.shutdown()


@pytest.mark.asyncio
async def test_pi_exiting_mid_turn_fails_the_turn_and_the_session(project: Project) -> None:
    runner, recorder = await _started(project)

    await _turn(runner, "exit")

    assert recorder.types[-2:] == ["turn.failed", "session.failed"]
    assert recorder.replay() is RemoteSessionState.FAILED
    await runner.close("rs_pi")


@pytest.mark.asyncio
async def test_a_model_that_could_pass_for_an_option_never_reaches_pi(project: Project) -> None:
    runner, recorder = await _started(project, model="--help")

    assert [(event["type"], event["payload"]) for event in recorder.events] == [
        ("session.failed", {"error": "model_refused"})
    ]


@pytest.mark.asyncio
async def test_a_pi_that_never_answers_fails_to_start(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pi_module, "READY_TIMEOUT_S", 0.5)
    recorder = _Recorder()
    silent = PiAdapter(command=[sys.executable, "-I", "-c", "import time; time.sleep(30)"])
    runner = Runner({project.id: project}, [silent], recorder)

    await runner.create_session("rs_pi", project_id="demo", agent="pi", model=None)

    assert [(event["type"], event["payload"]) for event in recorder.events] == [
        ("session.failed", {"error": "agent_start_failed"})
    ]


def test_pi_runs_on_otari_when_this_machine_is_set_up_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: "/opt/bin/pi")
    monkeypatch.setattr(
        "otari_agent.setup.pi_environment",
        lambda: {"OTARI_BASE_URL": "https://gw.test/api/v1", "OTARI_API_KEY": "tk-machine", "OTARI_MODELS": "a"},
    )
    monkeypatch.setenv("PI_CODING_AGENT_DIR", "/home/me/.pi-work")

    adapter = commands._pi_adapter()

    assert adapter.label == "Pi on Otari"
    assert adapter._env == {
        "PI_CODING_AGENT_DIR": "/home/me/.pi-work",
        "OTARI_BASE_URL": "https://gw.test/api/v1",
        "OTARI_API_KEY": "tk-machine",
        "OTARI_MODELS": "a",
    }


def test_pi_says_when_it_runs_on_its_own_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    def not_set_up() -> dict[str, str]:
        raise SetupError("pi is not set up for Otari on this machine.", reason="not_set_up")

    monkeypatch.setattr("shutil.which", lambda name: "/opt/bin/pi")
    monkeypatch.setattr("otari_agent.setup.pi_environment", not_set_up)

    assert commands._pi_adapter().label == "Pi (its own providers)"


def test_pi_must_be_installed_to_be_offered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: None)

    with pytest.raises(click.ClickException, match="--agent fake"):
        commands._pi_adapter()
