"""The versioned contract Otari Remote's clients and runners speak.

Every text field an agent fills (messages, tool and approval summaries) is untrusted: a client
renders it as text, never as markup.
"""

from typing import Annotated, Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from gateway.models.remote import (
    ApprovalOutcome,
    RemoteCommandKind,
    RemoteCommandStatus,
    RemoteEventType,
    RemoteSessionMode,
    RemoteSessionState,
    RunnerCommandKind,
    RunnerReachability,
)

REMOTE_SCHEMA_VERSION: Final = 1
MAX_TEXT_CHARS = 64_000
MAX_SUMMARY_CHARS = 500
MAX_EVENTS_PER_BATCH = 100
MAX_EVENTS_PER_READ = 500
MAX_ADVERTISED = 100
MAX_POLL_WAIT_S = 25
MAX_REVIEWED_FILES = 200
MAX_REVIEWED_PATH_CHARS = 1024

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
    mode: RemoteSessionMode = Field(
        default=RemoteSessionMode.AUTO,
        description="Sessions created before modes existed ran every tool, as ``auto`` does.",
    )


class SessionModeChangedPayload(_Payload):
    mode: RemoteSessionMode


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


class ReviewedFile(_Payload):
    path: str = Field(min_length=1, max_length=MAX_REVIEWED_PATH_CHARS, description="From the project's directory.")
    status: Literal["modified", "added", "deleted", "renamed", "copied", "type_changed", "conflicted", "untracked"]
    previous_path: str | None = Field(
        default=None, max_length=MAX_REVIEWED_PATH_CHARS, description="Where a renamed or copied file came from."
    )
    insertions: int | None = Field(default=None, ge=0, description="Unset for a binary or untracked file.")
    deletions: int | None = Field(default=None, ge=0)


class WorkspaceReviewedPayload(_Payload):
    """The project's Git status and its diff against ``HEAD``, as the runner read them. The paths
    and the diff are the project's content, as untrusted as agent text.
    """

    command_id: CommandId = Field(description="The ``review`` command this answers.")
    error: ErrorCode | None = Field(
        default=None, description="Why the runner could not read the changes, such as ``not_a_repository``."
    )
    branch: str | None = Field(default=None, max_length=256)
    head: str | None = Field(default=None, pattern=r"^[0-9a-f]{40,64}$")
    files: list[ReviewedFile] = Field(default_factory=list, max_length=MAX_REVIEWED_FILES)
    more_files: int = Field(default=0, ge=0, description="Changed files left out of ``files``.")
    diff: str = Field(default="", max_length=MAX_TEXT_CHARS, description="Unified, without untracked files.")
    diff_truncated: bool = False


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


class SessionModeChanged(_RemoteEvent):
    type: Literal[RemoteEventType.SESSION_MODE_CHANGED]
    payload: SessionModeChangedPayload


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


class WorkspaceReviewed(_RemoteEvent):
    type: Literal[RemoteEventType.WORKSPACE_REVIEWED]
    payload: WorkspaceReviewedPayload


RemoteEvent = Annotated[
    SessionCreated
    | SessionReady
    | SessionRunnerLost
    | SessionFailed
    | SessionClosed
    | SessionModeChanged
    | TurnStarted
    | TurnCompleted
    | TurnInterrupted
    | TurnFailed
    | ApprovalRequested
    | ApprovalResolved
    | AgentMessageDelta
    | AgentMessage
    | ToolStarted
    | ToolCompleted
    | WorkspaceReviewed,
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


class ApproveCommand(_Command):
    """Lets the tool call waiting on ``approval_id`` run. Taken once, and only while it waits."""

    kind: Literal[RemoteCommandKind.APPROVE]
    approval_id: Identifier


class DenyCommand(_Command):
    """Refuses the tool call waiting on ``approval_id``. Taken once, and only while it waits."""

    kind: Literal[RemoteCommandKind.DENY]
    approval_id: Identifier


class SetModeCommand(_Command):
    """Switches the session's mode for the tool calls that follow. Switching to ``auto`` approves a
    call that is waiting, and switching to ``plan`` denies it.
    """

    kind: Literal[RemoteCommandKind.SET_MODE]
    mode: RemoteSessionMode


class ReviewCommand(_Command):
    """Asks the runner for the project's Git status and diff, which arrive as ``workspace.reviewed``.
    Refused while another review of the session is on its way.
    """

    kind: Literal[RemoteCommandKind.REVIEW]


RemoteCommand = Annotated[
    MessageCommand | InterruptCommand | CloseCommand | ApproveCommand | DenyCommand | SetModeCommand | ReviewCommand,
    Field(discriminator="kind"),
]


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


class RunnerRegistration(BaseModel):
    """What a runner offers. Each registration replaces what it offered before."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=64)
    agents: list[AgentDescriptor] = Field(max_length=MAX_ADVERTISED)
    projects: list[Identifier] = Field(
        max_length=MAX_ADVERTISED, description="Project ids only. A project's path never leaves the runner."
    )


class RemoteRunnerPublic(BaseModel):
    id: str
    label: str
    reachability: RunnerReachability
    last_seen_at: AwareDatetime | None
    agents: list[AgentDescriptor]
    projects: list[str]


class CreateRemoteSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runner_id: Identifier
    project_id: Identifier = Field(description="One of the projects the runner advertises.")
    agent: Identifier = Field(description="One of the agents the runner advertises.")
    model: str | None = Field(default=None, min_length=1, max_length=256)
    mode: RemoteSessionMode | None = Field(
        default=None,
        description=(
            "Defaults to ``approval`` for an agent that can hold a tool call, and to ``auto`` for one that cannot,"
            " which takes no other mode."
        ),
    )


class RemoteSessionPublic(BaseModel):
    """A session's snapshot. Replaying its events after ``last_sequence`` brings a client up to date."""

    id: str
    runner_id: str
    runner_reachability: RunnerReachability = Field(
        description="Whether the session's runner is reporting. Apart from ``state``, which only events move."
    )
    project_id: str
    agent: str
    model: str | None
    state: RemoteSessionState
    mode: RemoteSessionMode
    last_sequence: int
    created_at: AwareDatetime
    updated_at: AwareDatetime


class RemoteEventPage(BaseModel):
    events: list[RemoteEvent]
    last_sequence: int = Field(description="The session's latest sequence when this page was read.")


class RemoteCommandReceipt(BaseModel):
    """Sending a command again with the same ``command_id`` returns this receipt as it now stands."""

    command_id: str
    kind: RunnerCommandKind
    status: RemoteCommandStatus
    error: str | None = Field(description="The runner's failure tag when ``status`` is ``failed``.")
    created_at: AwareDatetime


class RunnerCommand(BaseModel):
    """A command as its runner receives it. ``start`` carries the session's project, agent, model and
    mode; ``message`` carries the text, ``approve`` and ``deny`` the approval, ``set_mode`` the mode.
    """

    session_id: str
    command_id: str
    kind: RunnerCommandKind
    project_id: str | None = None
    agent: str | None = None
    model: str | None = None
    mode: RemoteSessionMode | None = None
    text: str | None = None
    approval_id: str | None = None


class RunnerCommandBatch(BaseModel):
    commands: list[RunnerCommand]


class RunnerEventBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[RunnerEvent] = Field(min_length=1, max_length=MAX_EVENTS_PER_BATCH)


class RunnerEventReceipt(BaseModel):
    sequences: list[int] = Field(description="Each event's sequence, in the order sent.")


class RunnerCommandAck(BaseModel):
    """``done`` once the runner carried a command out, ``failed`` with a tag when it could not."""

    model_config = ConfigDict(extra="forbid")

    status: Literal[RemoteCommandStatus.DONE, RemoteCommandStatus.FAILED]
    error: ErrorCode | None = None
