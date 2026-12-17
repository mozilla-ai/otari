"""The versioned contract Otari Remote's clients and runners speak.

Every text field an agent fills (messages, tool and approval summaries) is untrusted: a client
renders it as text, never as markup.
"""

from typing import Annotated, Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from gateway.models.remote import ApprovalOutcome, RemoteCommandKind, RemoteEventType, RemoteSessionState

REMOTE_SCHEMA_VERSION: Final = 1
MAX_TEXT_CHARS = 64_000
MAX_SUMMARY_CHARS = 500
MAX_EVENTS_PER_BATCH = 100

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
CommandId = Annotated[
    str,
    Field(
        pattern=r"^[A-Za-z0-9_-]{8,64}$",
        description="Chosen by the client. Sending the same id again returns the first result instead of a new turn.",
    ),
]
ErrorCode = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.]{0,63}$", description="A failure tag, never a message.")]
Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)]
Summary = Annotated[str, Field(min_length=1, max_length=MAX_SUMMARY_CHARS)]


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EmptyPayload(_Payload):
    pass


class SessionCreatedPayload(_Payload):
    runner_id: Identifier
    project_id: Identifier = Field(description="A project the runner advertises. Its path never leaves the runner.")
    agent: Identifier
    model: str | None = Field(default=None, max_length=256)


class SessionReadyPayload(_Payload):
    native_session_id: str | None = Field(
        default=None,
        max_length=256,
        description="The agent's own id for the session. Shown for correlation, never used to authorize.",
    )


class FailurePayload(_Payload):
    error: ErrorCode


class TurnStartedPayload(_Payload):
    command_id: CommandId
    text: Text


class ApprovalRequestedPayload(_Payload):
    approval_id: Identifier
    tool: Identifier
    summary: Summary
    expires_at: AwareDatetime


class ApprovalResolvedPayload(_Payload):
    approval_id: Identifier
    outcome: ApprovalOutcome


class AgentTextPayload(_Payload):
    message_id: Identifier
    text: Text


class ToolStartedPayload(_Payload):
    call_id: Identifier
    tool: Identifier
    summary: Summary | None = None


class ToolCompletedPayload(_Payload):
    call_id: Identifier
    is_error: bool


class _RemoteEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = REMOTE_SCHEMA_VERSION
    event_id: Identifier = Field(description="Chosen by whoever emits the event; a resent event keeps its id.")
    session_id: Identifier
    sequence: int = Field(ge=1, description="Gapless and increasing within a session; the replay cursor.")
    occurred_at: AwareDatetime
    turn_id: Identifier | None = None


class SessionCreated(_RemoteEvent):
    type: Literal[RemoteEventType.SESSION_CREATED]
    payload: SessionCreatedPayload


class SessionReady(_RemoteEvent):
    type: Literal[RemoteEventType.SESSION_READY]
    payload: SessionReadyPayload


class SessionRunnerLost(_RemoteEvent):
    type: Literal[RemoteEventType.SESSION_RUNNER_LOST]
    payload: EmptyPayload


class SessionFailed(_RemoteEvent):
    type: Literal[RemoteEventType.SESSION_FAILED]
    payload: FailurePayload


class SessionClosed(_RemoteEvent):
    type: Literal[RemoteEventType.SESSION_CLOSED]
    payload: EmptyPayload


class TurnStarted(_RemoteEvent):
    type: Literal[RemoteEventType.TURN_STARTED]
    turn_id: Identifier
    payload: TurnStartedPayload


class TurnCompleted(_RemoteEvent):
    type: Literal[RemoteEventType.TURN_COMPLETED]
    turn_id: Identifier
    payload: EmptyPayload


class TurnInterrupted(_RemoteEvent):
    type: Literal[RemoteEventType.TURN_INTERRUPTED]
    turn_id: Identifier
    payload: EmptyPayload


class TurnFailed(_RemoteEvent):
    type: Literal[RemoteEventType.TURN_FAILED]
    turn_id: Identifier
    payload: FailurePayload


class ApprovalRequested(_RemoteEvent):
    type: Literal[RemoteEventType.APPROVAL_REQUESTED]
    turn_id: Identifier
    payload: ApprovalRequestedPayload


class ApprovalResolved(_RemoteEvent):
    type: Literal[RemoteEventType.APPROVAL_RESOLVED]
    turn_id: Identifier
    payload: ApprovalResolvedPayload


class AgentMessageDelta(_RemoteEvent):
    type: Literal[RemoteEventType.AGENT_MESSAGE_DELTA]
    turn_id: Identifier
    payload: AgentTextPayload


class AgentMessage(_RemoteEvent):
    type: Literal[RemoteEventType.AGENT_MESSAGE]
    turn_id: Identifier
    payload: AgentTextPayload


class ToolStarted(_RemoteEvent):
    type: Literal[RemoteEventType.TOOL_STARTED]
    turn_id: Identifier
    payload: ToolStartedPayload


class ToolCompleted(_RemoteEvent):
    type: Literal[RemoteEventType.TOOL_COMPLETED]
    turn_id: Identifier
    payload: ToolCompletedPayload


RemoteEvent = Annotated[
    SessionCreated
    | SessionReady
    | SessionRunnerLost
    | SessionFailed
    | SessionClosed
    | TurnStarted
    | TurnCompleted
    | TurnInterrupted
    | TurnFailed
    | ApprovalRequested
    | ApprovalResolved
    | AgentMessageDelta
    | AgentMessage
    | ToolStarted
    | ToolCompleted,
    Field(discriminator="type"),
]


class _Command(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command_id: CommandId


class MessageCommand(_Command):
    kind: Literal[RemoteCommandKind.MESSAGE]
    text: Text


class InterruptCommand(_Command):
    kind: Literal[RemoteCommandKind.INTERRUPT]


class CloseCommand(_Command):
    kind: Literal[RemoteCommandKind.CLOSE]


RemoteCommand = Annotated[MessageCommand | InterruptCommand | CloseCommand, Field(discriminator="kind")]


class AgentCapabilities(BaseModel):
    """What a runner's adapter for one agent can really do. A false flag hides the operation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    interrupt: bool
    steer: bool = Field(description="Accepts a message while a turn runs, instead of refusing it as a conflict.")
    resume: bool = Field(description="Restarts the agent on its saved session after the agent process is gone.")
    approvals: bool = Field(description="Holds a tool call until a decision arrives, and denies it on expiry.")


class AgentDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    agent: Identifier
    label: str = Field(min_length=1, max_length=64)
    capabilities: AgentCapabilities


class RunnerEvent(BaseModel):
    """An event as a runner reports it: the gateway gives it its session and sequence, then checks the
    payload against the event's type.
    """

    model_config = ConfigDict(extra="forbid")

    event_id: Identifier = Field(description="Chosen by the runner. A resent event keeps its id and is recorded once.")
    type: RemoteEventType
    occurred_at: AwareDatetime
    turn_id: Identifier | None = None
    payload: dict[str, JsonValue]


class RemoteRunnerPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    label: str


class RemoteSessionPublic(BaseModel):
    """A session's snapshot. Replaying its events after ``last_sequence`` brings a client up to date."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    runner_id: str
    project_id: str
    agent: str
    model: str | None
    state: RemoteSessionState
    last_sequence: int
    created_at: AwareDatetime
    updated_at: AwareDatetime
