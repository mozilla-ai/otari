import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Body, Depends, Header, Path, Query, Request, status
from fastapi.responses import StreamingResponse

from gateway.api.deps.remote import (
    RemoteClientUser,
    RemoteRunnerCallerDep,
    RemoteSessionServiceDep,
    build_remote_session_service,
    get_remote_client_user,
    get_remote_runner_caller,
    remote_content_keys,
)
from gateway.api.key_scopes import key_scope
from gateway.container import Container
from gateway.core.config import GatewayConfig
from gateway.core.feature import CoreFeature
from gateway.core.surface import Surface
from gateway.schemas.remote import (
    MAX_EVENTS_PER_READ,
    MAX_POLL_WAIT_S,
    CreateRemoteSessionRequest,
    RemoteCommand,
    RemoteCommandReceipt,
    RemoteEvent,
    RemoteEventPage,
    RemoteRunnerPublic,
    RemoteSessionPublic,
    RunnerCommandAck,
    RunnerCommandBatch,
    RunnerEventBatch,
    RunnerEventReceipt,
    RunnerRegistration,
)
from gateway.services.remote import run_remote_liveness, run_remote_retention
from gateway.types.key_scope import KeyScope

router = APIRouter(prefix="/remote", tags=["remote"], dependencies=[Depends(get_remote_client_user)])
runner_router = APIRouter(prefix="/remote", tags=["remote"], dependencies=[Depends(get_remote_runner_caller)])

RunnerId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
SessionId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
CommandId = Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
_CONTROL = key_scope(KeyScope.REMOTE_CONTROL)
_RUN = key_scope(KeyScope.REMOTE_RUN)


@router.get("/runners", openapi_extra=_CONTROL)
async def list_remote_runners(user_id: RemoteClientUser, remote: RemoteSessionServiceDep) -> list[RemoteRunnerPublic]:
    """List your runners, what each offers, and whether each is reporting.

    Takes a dashboard session or an API key with `remote:control`.
    """
    return await remote.list_runners(user_id)


@router.post("/sessions", status_code=status.HTTP_201_CREATED, openapi_extra=_CONTROL)
async def create_remote_session(
    request: CreateRemoteSessionRequest, user_id: RemoteClientUser, remote: RemoteSessionServiceDep
) -> RemoteSessionPublic:
    """Start an agent session on one of your runners, in a project and with an agent it offers.

    The session starts in `created`; it becomes `ready` once the runner reports its agent is up.
    """
    return await remote.create_session(user_id, request)


@router.get("/sessions", openapi_extra=_CONTROL)
async def list_remote_sessions(
    user_id: RemoteClientUser,
    remote: RemoteSessionServiceDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> list[RemoteSessionPublic]:
    """List your sessions, most recently active first."""
    return await remote.list_sessions(user_id, limit=limit)


@router.get("/sessions/{session_id}", openapi_extra=_CONTROL)
async def get_remote_session(
    session_id: SessionId, user_id: RemoteClientUser, remote: RemoteSessionServiceDep
) -> RemoteSessionPublic:
    """Read one of your sessions. Anyone else's answers 404."""
    return await remote.get_session(user_id, session_id)


@router.get("/sessions/{session_id}/events", openapi_extra=_CONTROL)
async def list_remote_session_events(
    session_id: SessionId,
    user_id: RemoteClientUser,
    remote: RemoteSessionServiceDep,
    after: Annotated[int, Query(ge=0, description="Return events after this sequence.")] = 0,
    limit: Annotated[int, Query(ge=1, le=MAX_EVENTS_PER_READ)] = MAX_EVENTS_PER_READ,
) -> RemoteEventPage:
    """Read a session's events in order. Agent text in them is untrusted: render it as text."""
    return await remote.read_events(user_id, session_id, after=after, limit=limit)


@router.get(
    "/sessions/{session_id}/events/stream",
    openapi_extra=_CONTROL,
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}}},
)
async def stream_remote_session_events(
    session_id: SessionId,
    user_id: RemoteClientUser,
    remote: RemoteSessionServiceDep,
    after: Annotated[int, Query(ge=0, description="Send events after this sequence.")] = 0,
    last_event_id: Annotated[
        int | None, Header(ge=0, description="Set by a reconnecting EventSource; wins over `after` when later.")
    ] = None,
) -> StreamingResponse:
    """Follow a session's events as Server-Sent Events: those already recorded, then each as it arrives.

    Each message's `id` is the event's sequence and its `data` the event as JSON, so a client that
    reconnects with `Last-Event-ID` misses none and gets none twice. A comment line is sent every
    15 seconds while the session is quiet. The stream ends after a closed session's last event, or
    after 5 minutes: reconnect to keep following. Agent text in events is untrusted: render it as text.
    """
    events = await remote.follow_events(user_id, session_id, after=max(after, last_event_id or 0))
    return StreamingResponse(
        _server_sent(events), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
    )


async def _server_sent(events: AsyncIterator[RemoteEvent | None]) -> AsyncIterator[str]:
    async for event in events:
        if event is None:
            yield ": keepalive\n\n"
        else:
            yield f"id: {event.sequence}\ndata: {event.model_dump_json()}\n\n"


@router.post("/sessions/{session_id}/commands", status_code=status.HTTP_202_ACCEPTED, openapi_extra=_CONTROL)
async def send_remote_command(
    session_id: SessionId,
    command: Annotated[RemoteCommand, Body()],
    user_id: RemoteClientUser,
    remote: RemoteSessionServiceDep,
) -> RemoteCommandReceipt:
    """Queue a message, an interrupt, a close, a decision on a waiting tool call, a mode switch, or a
    review of the project's changes for the session's runner.

    A message is refused with 409 while a turn is running or queued, and an interrupt while none
    is. An `approve` or `deny` is refused with 409 unless its approval is waiting and unexpired, and
    each approval takes one decision. A `review` is refused with 409 while another is on its way;
    its answer arrives as a `workspace.reviewed` event. Sending the same `command_id` again returns
    the first command's receipt.
    """
    return await remote.send_command(user_id, session_id, command)


@runner_router.post("/runners", status_code=status.HTTP_201_CREATED, openapi_extra=_RUN)
async def register_remote_runner(
    registration: RunnerRegistration, caller: RemoteRunnerCallerDep, remote: RemoteSessionServiceDep
) -> RemoteRunnerPublic:
    """Register a runner for the calling key's member, in the key's workspace.

    Runner routes take only an API key with `remote:run`, never a dashboard session.
    """
    return await remote.register_runner(caller.user_id, caller.workspace_id, registration)


@runner_router.put("/runners/{runner_id}", openapi_extra=_RUN)
async def refresh_remote_runner(
    runner_id: RunnerId,
    registration: RunnerRegistration,
    caller: RemoteRunnerCallerDep,
    remote: RemoteSessionServiceDep,
) -> RemoteRunnerPublic:
    """Replace what a runner offers, as it starts again.

    A runner starts again with no agent running, so the sessions its last process ran fail with
    ``session_lost``.
    """
    return await remote.refresh_runner(caller.user_id, runner_id, registration)


@runner_router.post("/runners/{runner_id}/poll", openapi_extra=_RUN)
async def poll_remote_commands(
    request: Request,
    runner_id: RunnerId,
    caller: RemoteRunnerCallerDep,
    remote: RemoteSessionServiceDep,
    wait: Annotated[float, Query(ge=0, le=MAX_POLL_WAIT_S, description="Seconds to wait for a command.")] = 0,
) -> RunnerCommandBatch:
    """Claim the commands queued for this runner's sessions, in the order each session was sent them.

    Each command is handed out once. Polling also tells the gateway the runner is reachable.
    """
    commands = await remote.poll_commands(caller.user_id, runner_id, wait_s=wait, gone=request.is_disconnected)
    return RunnerCommandBatch(commands=commands)


@runner_router.post("/runners/{runner_id}/sessions/{session_id}/events", openapi_extra=_RUN)
async def report_remote_events(
    runner_id: RunnerId,
    session_id: SessionId,
    batch: RunnerEventBatch,
    caller: RemoteRunnerCallerDep,
    remote: RemoteSessionServiceDep,
) -> RunnerEventReceipt:
    """Record events from a session bound to this runner. A resent event is recorded once."""
    sequences = await remote.append_runner_events(caller.user_id, runner_id, session_id, batch.events)
    return RunnerEventReceipt(sequences=sequences)


@runner_router.post("/runners/{runner_id}/sessions/{session_id}/commands/{command_id}/ack", openapi_extra=_RUN)
async def ack_remote_command(
    runner_id: RunnerId,
    session_id: SessionId,
    command_id: CommandId,
    ack: RunnerCommandAck,
    caller: RemoteRunnerCallerDep,
    remote: RemoteSessionServiceDep,
) -> RemoteCommandReceipt:
    """Say whether the runner carried out a command it claimed. The first answer stands."""
    return await remote.ack_command(caller.user_id, runner_id, session_id, command_id, ack)


async def _worker(config: GatewayConfig, container: Container) -> None:
    keys = remote_content_keys(container)
    await asyncio.gather(
        run_remote_retention(
            lambda uow: build_remote_session_service(uow, None), retention_days=config.remote_retention_days
        ),
        run_remote_liveness(lambda uow: build_remote_session_service(uow, keys)),
    )


FEATURE = CoreFeature(
    name="remote",
    surface=Surface("remote"),
    enabled=lambda config: config.remote_enabled,
    routers=lambda config: (router, runner_router),
    worker=_worker,
)
