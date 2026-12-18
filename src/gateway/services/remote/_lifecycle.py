"""How a session's events move its state.

The state is a fold over the session's events, so any client that replays them arrives at the same
answer as the gateway.
"""

from types import MappingProxyType

from gateway.exceptions.remote_exceptions import RemoteSessionTransitionError
from gateway.models.remote import RemoteEventType, RemoteSessionState

_E = RemoteEventType
_S = RemoteSessionState

_ENDING = {_E.SESSION_FAILED: _S.FAILED, _E.SESSION_CLOSED: _S.CLOSED}
_TURN_ENDED = {_E.TURN_COMPLETED: _S.READY, _E.TURN_INTERRUPTED: _S.READY, _E.TURN_FAILED: _S.READY}

TRANSITIONS: MappingProxyType[_S, MappingProxyType[_E, _S]] = MappingProxyType(
    {
        state: MappingProxyType(moves)
        for state, moves in {
            _S.CREATED: {_E.SESSION_READY: _S.READY, **_ENDING},
            _S.READY: {_E.TURN_STARTED: _S.RUNNING, **_ENDING},
            _S.RUNNING: {
                **_TURN_ENDED,
                _E.APPROVAL_REQUESTED: _S.WAITING_APPROVAL,
                _E.SESSION_RUNNER_LOST: _S.UNKNOWN,
                **_ENDING,
            },
            _S.WAITING_APPROVAL: {
                _E.APPROVAL_RESOLVED: _S.RUNNING,
                _E.TURN_INTERRUPTED: _S.READY,
                _E.TURN_FAILED: _S.READY,
                _E.SESSION_RUNNER_LOST: _S.UNKNOWN,
                **_ENDING,
            },
            _S.UNKNOWN: {
                _E.SESSION_READY: _S.READY,
                **_TURN_ENDED,
                _E.APPROVAL_REQUESTED: _S.WAITING_APPROVAL,
                _E.APPROVAL_RESOLVED: _S.RUNNING,
                **_ENDING,
            },
            _S.FAILED: {_E.SESSION_CLOSED: _S.CLOSED},
            _S.CLOSED: {},
        }.items()
    }
)

# Output of a turn: it moves no state, and arrives only while a turn may be producing it. A runner
# lost mid-turn can still deliver what the agent wrote before the loss.
ACTIVITY_EVENTS = frozenset({_E.AGENT_MESSAGE_DELTA, _E.AGENT_MESSAGE, _E.TOOL_STARTED, _E.TOOL_COMPLETED})
_ACTIVE_STATES = frozenset({_S.RUNNING, _S.WAITING_APPROVAL, _S.UNKNOWN})
# A setting or a report that moves no state, taken while the session is open.
OPEN_EVENTS = frozenset({_E.SESSION_MODE_CHANGED, _E.WORKSPACE_REVIEWED})
_OPEN_STATES = frozenset({_S.CREATED, _S.READY, *_ACTIVE_STATES})


def next_session_state(state: RemoteSessionState | None, event: RemoteEventType) -> RemoteSessionState:
    """The state ``event`` leaves a session in; ``None`` is a session with no events yet."""
    if state is None:
        if event is _E.SESSION_CREATED:
            return _S.CREATED
        raise RemoteSessionTransitionError(state, event)
    if event in ACTIVITY_EVENTS or event in OPEN_EVENTS:
        if state in (_ACTIVE_STATES if event in ACTIVITY_EVENTS else _OPEN_STATES):
            return state
        raise RemoteSessionTransitionError(state, event)
    next_state = TRANSITIONS[state].get(event)
    if next_state is None:
        raise RemoteSessionTransitionError(state, event)
    return next_state
