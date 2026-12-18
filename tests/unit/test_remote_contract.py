"""The Otari Remote contract fixtures parse, replay to the state they claim, and cover the contract.

Runner and dashboard tests replay these same fixtures, so a change here is a contract change.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from gateway.exceptions.remote_exceptions import RemoteSessionTransitionError
from gateway.models.remote import RemoteCommandKind, RemoteEventType, RemoteSessionState
from gateway.schemas.remote import MAX_TEXT_CHARS, AgentDescriptor, RemoteCommand, RemoteEvent
from gateway.services.remote import next_session_state
from gateway.services.remote._lifecycle import ACTIVITY_EVENTS, TRANSITIONS

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "remote"
_SCENARIOS = sorted(path.name for path in _FIXTURES.glob("*.json") if "events" in json.loads(path.read_text()))
_EVENTS = TypeAdapter(list[RemoteEvent])
_EVENT = TypeAdapter(RemoteEvent)
_COMMAND = TypeAdapter(RemoteCommand)


def _load(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((_FIXTURES / name).read_text())
    return loaded


def _fold(events: list[Any]) -> RemoteSessionState | None:
    state: RemoteSessionState | None = None
    for event in events:
        state = next_session_state(state, event.type)
    return state


@pytest.mark.parametrize("name", _SCENARIOS)
def test_scenario_round_trips_and_replays_to_its_final_state(name: str) -> None:
    scenario = _load(name)
    events = _EVENTS.validate_python(scenario["events"])

    assert _EVENTS.dump_python(events, mode="json", exclude_none=True) == scenario["events"]
    assert [event.sequence for event in events] == list(range(1, len(events) + 1))
    assert len({event.event_id for event in events}) == len(events)
    assert len({event.session_id for event in events}) == 1
    assert _fold(events) == RemoteSessionState(scenario["final_state"])


def test_scenarios_use_every_event_type() -> None:
    used = {event["type"] for name in _SCENARIOS for event in _load(name)["events"]}

    assert used == set(RemoteEventType)


def test_command_fixtures_cover_every_kind() -> None:
    commands = [_COMMAND.validate_python(command) for command in _load("commands.json")["commands"]]

    assert {command.kind for command in commands} == set(RemoteCommandKind)


def test_agent_fixture_parses() -> None:
    agents = [AgentDescriptor.model_validate(agent) for agent in _load("agents.json")["agents"]]

    assert agents


def test_only_session_created_opens_a_session() -> None:
    assert next_session_state(None, RemoteEventType.SESSION_CREATED) is RemoteSessionState.CREATED
    for event in set(RemoteEventType) - {RemoteEventType.SESSION_CREATED}:
        with pytest.raises(RemoteSessionTransitionError):
            next_session_state(None, event)


def test_every_state_has_an_entry_and_takes_no_second_session_created() -> None:
    assert set(TRANSITIONS) == set(RemoteSessionState)
    for state in RemoteSessionState:
        with pytest.raises(RemoteSessionTransitionError):
            next_session_state(state, RemoteEventType.SESSION_CREATED)


def test_a_closed_session_takes_no_event() -> None:
    for event in RemoteEventType:
        with pytest.raises(RemoteSessionTransitionError):
            next_session_state(RemoteSessionState.CLOSED, event)


def test_every_open_state_can_be_closed() -> None:
    for state in set(RemoteSessionState) - {RemoteSessionState.CLOSED}:
        assert next_session_state(state, RemoteEventType.SESSION_CLOSED) is RemoteSessionState.CLOSED


@pytest.mark.parametrize(
    ("state", "event"),
    [
        (RemoteSessionState.RUNNING, RemoteEventType.TURN_STARTED),
        (RemoteSessionState.WAITING_APPROVAL, RemoteEventType.TURN_STARTED),
        (RemoteSessionState.UNKNOWN, RemoteEventType.TURN_STARTED),
        (RemoteSessionState.RUNNING, RemoteEventType.APPROVAL_RESOLVED),
        (RemoteSessionState.WAITING_APPROVAL, RemoteEventType.APPROVAL_REQUESTED),
        (RemoteSessionState.WAITING_APPROVAL, RemoteEventType.TURN_COMPLETED),
        (RemoteSessionState.READY, RemoteEventType.SESSION_RUNNER_LOST),
        (RemoteSessionState.READY, RemoteEventType.SESSION_READY),
        (RemoteSessionState.FAILED, RemoteEventType.SESSION_READY),
        (RemoteSessionState.FAILED, RemoteEventType.SESSION_MODE_CHANGED),
        (RemoteSessionState.CLOSED, RemoteEventType.WORKSPACE_REVIEWED),
    ],
)
def test_refused_transitions(state: RemoteSessionState, event: RemoteEventType) -> None:
    with pytest.raises(RemoteSessionTransitionError) as refused:
        next_session_state(state, event)

    assert refused.value.status_code == 409


@pytest.mark.parametrize("event", sorted(ACTIVITY_EVENTS))
def test_turn_output_keeps_the_state_and_arrives_only_during_a_turn(event: RemoteEventType) -> None:
    for state in (RemoteSessionState.RUNNING, RemoteSessionState.WAITING_APPROVAL, RemoteSessionState.UNKNOWN):
        assert next_session_state(state, event) is state
    for state in (RemoteSessionState.CREATED, RemoteSessionState.READY, RemoteSessionState.FAILED):
        with pytest.raises(RemoteSessionTransitionError):
            next_session_state(state, event)


@pytest.mark.parametrize("event", [RemoteEventType.SESSION_MODE_CHANGED, RemoteEventType.WORKSPACE_REVIEWED])
def test_a_mode_change_or_a_review_keeps_the_state_of_any_open_session(event: RemoteEventType) -> None:
    for state in set(RemoteSessionState) - {RemoteSessionState.FAILED, RemoteSessionState.CLOSED}:
        assert next_session_state(state, event) is state


def test_a_runner_back_from_a_loss_can_report_how_its_approval_ended() -> None:
    assert (
        next_session_state(RemoteSessionState.UNKNOWN, RemoteEventType.APPROVAL_RESOLVED) is RemoteSessionState.RUNNING
    )


def _turn_started(**changes: Any) -> dict[str, Any]:
    event: dict[str, Any] = next(e for e in _load("turn.json")["events"] if e["type"] == "turn.started")
    return {**event, **changes}


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": 2},
        {"sequence": 0},
        {"occurred_at": "2026-12-17T10:00:00"},
        {"turn_id": None},
        {"type": "turn.paused"},
        {"unexpected": True},
        {"session_id": "rs 01"},
        {"payload": {"command_id": "cmd_client_0001", "text": "x" * (MAX_TEXT_CHARS + 1)}},
        {"payload": {"command_id": "short", "text": "Run the tests"}},
        {"payload": {"command_id": "cmd_client_0001", "text": "Run the tests", "extra": 1}},
    ],
    ids=[
        "future_schema_version",
        "sequence_zero",
        "naive_time",
        "turn_event_without_turn",
        "unknown_type",
        "unknown_field",
        "id_with_space",
        "text_too_long",
        "command_id_too_short",
        "unknown_payload_field",
    ],
)
def test_malformed_events_are_refused(changes: dict[str, Any]) -> None:
    _EVENT.validate_python(_turn_started())
    with pytest.raises(ValidationError):
        _EVENT.validate_python(_turn_started(**changes))
