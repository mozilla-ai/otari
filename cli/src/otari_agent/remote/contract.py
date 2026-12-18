"""The event vocabulary of the gateway's Remote contract (``gateway.schemas.remote``), which this
package cannot import. A gateway test keeps the two in step.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import Any

SESSION_READY = "session.ready"
SESSION_FAILED = "session.failed"
SESSION_CLOSED = "session.closed"
SESSION_MODE_CHANGED = "session.mode_changed"
TURN_STARTED = "turn.started"
TURN_COMPLETED = "turn.completed"
TURN_INTERRUPTED = "turn.interrupted"
TURN_FAILED = "turn.failed"
APPROVAL_REQUESTED = "approval.requested"
APPROVAL_RESOLVED = "approval.resolved"
AGENT_MESSAGE_DELTA = "agent.message.delta"
AGENT_MESSAGE = "agent.message"
TOOL_STARTED = "tool.started"
TOOL_COMPLETED = "tool.completed"
WORKSPACE_REVIEWED = "workspace.reviewed"

RUNNER_EVENT_TYPES = frozenset(
    {
        SESSION_READY,
        SESSION_FAILED,
        SESSION_CLOSED,
        SESSION_MODE_CHANGED,
        TURN_STARTED,
        TURN_COMPLETED,
        TURN_INTERRUPTED,
        TURN_FAILED,
        APPROVAL_REQUESTED,
        APPROVAL_RESOLVED,
        AGENT_MESSAGE_DELTA,
        AGENT_MESSAGE,
        TOOL_STARTED,
        TOOL_COMPLETED,
        WORKSPACE_REVIEWED,
    }
)
TURN_ENDS = frozenset({TURN_COMPLETED, TURN_INTERRUPTED, TURN_FAILED})

MODE_APPROVAL = "approval"
MODE_PLAN = "plan"
MODE_AUTO = "auto"
MODES = frozenset({MODE_APPROVAL, MODE_PLAN, MODE_AUTO})

APPROVED = "approved"
DENIED = "denied"
EXPIRED = "expired"

MAX_TEXT_CHARS = 64_000
MAX_SUMMARY_CHARS = 500
IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def runner_event(event_type: str, payload: dict[str, Any], *, turn_id: str | None = None) -> dict[str, Any]:
    """An event as the gateway's runner route takes it: the gateway adds the session and sequence."""
    return {
        "event_id": new_id("evt"),
        "type": event_type,
        "occurred_at": datetime.now(UTC).isoformat(),
        "turn_id": turn_id,
        "payload": payload,
    }
