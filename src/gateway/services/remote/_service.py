import asyncio
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta

from pydantic import TypeAdapter, ValidationError

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.remote_exceptions import (
    RemoteCommandIdReusedError,
    RemoteCommandNotFoundError,
    RemoteCommandRefusedError,
    RemoteEventRefusedError,
    RemoteRunnerNotFoundError,
    RemoteSessionBusyError,
    RemoteSessionNotFoundError,
    RemoteSessionRefusedError,
)
from gateway.models.remote import (
    ApprovalDecision,
    ApprovalOutcome,
    RemoteCommand,
    RemoteCommandKind,
    RemoteCommandStatus,
    RemoteEventType,
    RemoteRunner,
    RemoteSession,
    RemoteSessionMode,
    RemoteSessionState,
    RunnerCommandKind,
    RunnerReachability,
    new_remote_session_id,
)
from gateway.ports.content_key_port import ContentKeyPort
from gateway.repositories.remote import RemoteRepositories
from gateway.schemas.remote import (
    MAX_EVENTS_PER_BATCH,
    MAX_EVENTS_PER_READ,
    MAX_POLL_WAIT_S,
    REMOTE_SCHEMA_VERSION,
    AgentDescriptor,
    ApprovalRequested,
    ApprovalResolved,
    ApproveCommand,
    CreateRemoteSessionRequest,
    DenyCommand,
    MessageCommand,
    RemoteCommandReceipt,
    RemoteEvent,
    RemoteEventPage,
    RemoteRunnerPublic,
    RemoteSessionPublic,
    RunnerCommand,
    RunnerCommandAck,
    RunnerEvent,
    RunnerRegistration,
    SessionModeChanged,
    SetModeCommand,
)
from gateway.schemas.remote import (
    RemoteCommand as ClientCommand,
)
from gateway.services.remote._lifecycle import next_session_state
from gateway.services.remote._sealing import (
    new_session_key,
    open_session_key,
    seal,
    seal_text,
    unseal,
    unseal_text,
)
from gateway.services.remote._signals import SESSION_SIGNALS, SessionSignals

_EVENT: TypeAdapter[RemoteEvent] = TypeAdapter(RemoteEvent)
# Facts only the gateway can know: that a session exists, and that its runner stopped reporting.
_GATEWAY_EVENTS = frozenset({RemoteEventType.SESSION_CREATED, RemoteEventType.SESSION_RUNNER_LOST})
ONLINE_WITHIN = timedelta(seconds=60)
OFFLINE_AFTER = timedelta(minutes=5)
# A message its runner claimed this long ago and never answered no longer holds the session busy.
CLAIM_LEASE = timedelta(minutes=2)
POLL_INTERVAL_S = 1.0
# A stream not woken by its own process checks this often for events another process recorded.
STREAM_CHECK_S = 2.0
STREAM_KEEPALIVE_S = 15.0
STREAM_MAX_S = 300.0
MAX_COMMANDS_PER_POLL = 50
SESSION_LOST = "session_lost"
_INTERRUPTIBLE = frozenset(
    {RemoteSessionState.RUNNING, RemoteSessionState.WAITING_APPROVAL, RemoteSessionState.UNKNOWN}
)
_IDLE = frozenset({RemoteSessionState.CREATED, RemoteSessionState.READY})
_MID_TURN = frozenset({RemoteSessionState.RUNNING, RemoteSessionState.WAITING_APPROVAL})
_ENDED = frozenset({RemoteSessionState.FAILED, RemoteSessionState.CLOSED})


def _utcnow() -> datetime:
    return datetime.now(UTC)


def reachability(last_seen_at: datetime | None, now: datetime) -> RunnerReachability:
    if last_seen_at is None or now - last_seen_at > OFFLINE_AFTER:
        return RunnerReachability.OFFLINE
    if now - last_seen_at > ONLINE_WITHIN:
        return RunnerReachability.STALE
    return RunnerReachability.ONLINE


def _receipt(command: RemoteCommand) -> RemoteCommandReceipt:
    return RemoteCommandReceipt(
        command_id=command.command_id,
        kind=RunnerCommandKind(command.kind),
        status=RemoteCommandStatus(command.status),
        error=command.error,
        created_at=command.created_at,
    )


def _agent(runner: RemoteRunner, agent: str) -> AgentDescriptor | None:
    for descriptor in runner.agents:
        if descriptor.get("agent") == agent:
            return AgentDescriptor.model_validate(descriptor)
    return None


class RemoteSessionService:
    """Every read and write is scoped to the session's own user; anyone else gets a 404."""

    def __init__(
        self,
        uow: UnitOfWork,
        repositories: RemoteRepositories,
        *,
        keys: ContentKeyPort | None,
        clock: Callable[[], datetime] = _utcnow,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        signals: SessionSignals = SESSION_SIGNALS,
    ) -> None:
        self._uow = uow
        self._repos = repositories
        self._keys = keys
        self._clock = clock
        self._sleep = sleep
        self._signals = signals

    async def register_runner(
        self, user_id: str, workspace_id: uuid.UUID, registration: RunnerRegistration
    ) -> RemoteRunnerPublic:
        async with self._uow:
            runner = await self._repos.runners.add(
                user_id=user_id,
                workspace_id=workspace_id,
                label=registration.label,
                seen_at=self._clock(),
                agents=[agent.model_dump(mode="json") for agent in registration.agents],
                projects=list(dict.fromkeys(registration.projects)),
            )
            return self._runner_public(runner)

    async def refresh_runner(
        self, user_id: str, runner_id: str, registration: RunnerRegistration
    ) -> RemoteRunnerPublic:
        """A runner registers again as it starts, running no agent yet: the sessions its last process
        ran were lost with it, so each fails, its waiting approval expires and its pending commands fail.
        """
        async with self._uow:
            runner = await self._owned_runner(runner_id, user_id)
            runner = await self._repos.runners.update(
                runner,
                {
                    "label": registration.label,
                    "agents": [agent.model_dump(mode="json") for agent in registration.agents],
                    "projects": list(dict.fromkeys(registration.projects)),
                    "last_seen_at": self._clock(),
                },
            )
            lost = await self._fail_lost_sessions(runner)
            public = self._runner_public(runner)
        for session_id in lost:
            self._signals.notify(session_id)
        return public

    async def _fail_lost_sessions(self, runner: RemoteRunner) -> list[str]:
        """A session whose start is still queued has not reached a runner yet, so it is not lost."""
        lost: list[str] = []
        for session in await self._repos.sessions.open_on_runner(runner.id):
            if session.state == RemoteSessionState.CREATED and await self._repos.commands.has_queued(
                session.id, RunnerCommandKind.START
            ):
                continue
            failed = RunnerEvent(
                event_id=f"evt_{uuid.uuid4().hex}",
                type=RemoteEventType.SESSION_FAILED,
                occurred_at=self._clock(),
                payload={"error": SESSION_LOST},
            )
            await self._append(session.id, runner.user_id, await self._session_key(session), [failed])
            await self._repos.commands.fail_unfinished(session.id, error=SESSION_LOST, now=self._clock())
            lost.append(session.id)
        return lost

    async def list_runners(self, user_id: str) -> list[RemoteRunnerPublic]:
        async with self._uow:
            return [self._runner_public(runner) for runner in await self._repos.runners.list_owned(user_id)]

    async def create_session(self, user_id: str, request: CreateRemoteSessionRequest) -> RemoteSessionPublic:
        """Queues a ``start`` for the runner, which reports ``session.ready`` once its agent is up."""
        async with self._uow:
            runner = await self._owned_runner(request.runner_id, user_id)
            if request.project_id not in runner.projects:
                raise RemoteSessionRefusedError(f"runner {runner.id} does not offer project {request.project_id}")
            agent = _agent(runner, request.agent)
            if agent is None:
                raise RemoteSessionRefusedError(f"runner {runner.id} does not offer agent {request.agent}")
            holds_calls = agent.capabilities.approvals
            mode = request.mode or (RemoteSessionMode.APPROVAL if holds_calls else RemoteSessionMode.AUTO)
            if mode != RemoteSessionMode.AUTO and not holds_calls:
                raise RemoteSessionRefusedError(f"{request.agent} cannot hold a tool call, so it runs only in auto")
            session_id = new_remote_session_id()
            key = await new_session_key(self._keys, workspace_id=runner.workspace_id, session_id=session_id)
            session = await self._repos.sessions.add(
                session_id=session_id,
                user_id=user_id,
                workspace_id=runner.workspace_id,
                runner_id=runner.id,
                project_id=request.project_id,
                agent=request.agent,
                model=request.model,
                mode=mode,
                content_key_wrapper=key.wrapper,
                content_key_wrapped=key.wrapped,
                now=self._clock(),
            )
            created = RunnerEvent(
                event_id=f"evt_{uuid.uuid4().hex}",
                type=RemoteEventType.SESSION_CREATED,
                occurred_at=self._clock(),
                payload={
                    "runner_id": runner.id,
                    "project_id": request.project_id,
                    "agent": request.agent,
                    "model": request.model,
                    "mode": mode,
                },
            )
            await self._append(session.id, user_id, key.plaintext, [created])
            await self._repos.commands.add(
                session_id=session.id,
                command_id=f"cmd_{uuid.uuid4().hex}",
                kind=RunnerCommandKind.START,
                sealed_text=None,
                now=self._clock(),
            )
            return self._session_public(session, runner)

    async def get_session(self, user_id: str, session_id: str) -> RemoteSessionPublic:
        async with self._uow:
            session = await self._owned_session(session_id, user_id)
            runner = await self._repos.runners.get_owned(session.runner_id, user_id)
            return self._session_public(session, runner)

    async def list_sessions(self, user_id: str, *, limit: int = 50) -> list[RemoteSessionPublic]:
        async with self._uow:
            sessions = await self._repos.sessions.list_owned(user_id, limit=limit)
            runners = {runner.id: runner for runner in await self._repos.runners.list_owned(user_id)}
            return [self._session_public(session, runners.get(session.runner_id)) for session in sessions]

    async def send_command(self, user_id: str, session_id: str, command: ClientCommand) -> RemoteCommandReceipt:
        """Sending a ``command_id`` again returns the first command's receipt, whatever the session's
        state is now.
        """
        async with self._uow:
            session = await self._repos.sessions.lock_owned(session_id, user_id)
            if session is None:
                raise RemoteSessionNotFoundError()
            existing = await self._repos.commands.get_in_session(session_id, command.command_id)
            if existing is not None:
                await self._check_same_command(session, existing, command)
                return _receipt(existing)
            state = RemoteSessionState(session.state)
            sealed_text = None
            if state == RemoteSessionState.CLOSED:
                raise RemoteCommandRefusedError("the session is closed")
            if isinstance(command, MessageCommand):
                if state in _ENDED:
                    raise RemoteCommandRefusedError(f"the session is {state}")
                busy = await self._repos.commands.has_pending(
                    session_id, RunnerCommandKind.MESSAGE, claimed_since=self._clock() - CLAIM_LEASE
                )
                if state not in _IDLE or busy:
                    raise RemoteSessionBusyError()
                key = await self._session_key(session)
                sealed_text = seal_text(key, command.text, session_id=session_id, command_id=command.command_id)
            elif command.kind == RemoteCommandKind.INTERRUPT:
                if state not in _INTERRUPTIBLE:
                    raise RemoteCommandRefusedError("no turn is running")
                runner = await self._repos.runners.get_owned(session.runner_id, user_id)
                agent = None if runner is None else _agent(runner, session.agent)
                if agent is None or not agent.capabilities.interrupt:
                    raise RemoteCommandRefusedError(f"{session.agent} cannot be interrupted")
            elif isinstance(command, ApproveCommand | DenyCommand):
                await self._decide(session, user_id, command)
            elif isinstance(command, SetModeCommand):
                if state in _ENDED:
                    raise RemoteCommandRefusedError(f"the session is {state}")
                runner = await self._repos.runners.get_owned(session.runner_id, user_id)
                agent = None if runner is None else _agent(runner, session.agent)
                holds_calls = agent is not None and agent.capabilities.approvals
                if command.mode != RemoteSessionMode.AUTO and not holds_calls:
                    raise RemoteCommandRefusedError(f"{session.agent} cannot hold a tool call")
            elif command.kind == RemoteCommandKind.REVIEW:
                if state in _ENDED:
                    raise RemoteCommandRefusedError(f"the session is {state}")
                if await self._repos.commands.has_pending(
                    session_id, RunnerCommandKind.REVIEW, claimed_since=self._clock() - CLAIM_LEASE
                ):
                    raise RemoteCommandRefusedError("a review of this session is already on its way")
            queued = await self._repos.commands.add(
                session_id=session_id,
                command_id=command.command_id,
                kind=RunnerCommandKind(command.kind),
                sealed_text=sealed_text,
                approval_id=command.approval_id if isinstance(command, ApproveCommand | DenyCommand) else None,
                mode=command.mode if isinstance(command, SetModeCommand) else None,
                now=self._clock(),
            )
            return _receipt(queued)

    async def _decide(self, session: RemoteSession, user_id: str, command: ApproveCommand | DenyCommand) -> None:
        """A decision is bound to its session, its approval and the deciding user, and taken once: a
        second decision, even the same one under a new ``command_id``, is refused.
        """
        if session.state != RemoteSessionState.WAITING_APPROVAL:
            raise RemoteCommandRefusedError("no tool call is waiting for a decision")
        decision = ApprovalDecision.APPROVED if isinstance(command, ApproveCommand) else ApprovalDecision.DENIED
        decided = await self._repos.approvals.decide(
            session.id,
            command.approval_id,
            decision=decision,
            user_id=user_id,
            command_id=command.command_id,
            now=self._clock(),
        )
        if not decided:
            raise RemoteCommandRefusedError("this approval is no longer waiting for a decision")

    async def poll_commands(
        self,
        user_id: str,
        runner_id: str,
        *,
        wait_s: float,
        gone: Callable[[], Awaitable[bool]] | None = None,
    ) -> list[RunnerCommand]:
        """Claims what is queued for the runner, waiting up to ``wait_s`` for something to arrive.

        Each check is its own Unit of Work, so no database connection is held while waiting. Once
        ``gone`` says the runner stopped listening, nothing more is claimed: a command claimed for a
        runner that never reads it would be lost.
        """
        deadline = self._clock() + timedelta(seconds=min(max(wait_s, 0.0), MAX_POLL_WAIT_S))
        while True:
            if gone is not None and await gone():
                return []
            commands = await self._claim(user_id, runner_id)
            remaining = (deadline - self._clock()).total_seconds()
            if commands or remaining <= 0:
                return commands
            await self._sleep(min(POLL_INTERVAL_S, remaining))

    async def append_runner_events(
        self, user_id: str, runner_id: str, session_id: str, events: Sequence[RunnerEvent]
    ) -> list[int]:
        """The sequence of each event, in order. A resent ``event_id`` keeps the sequence it was first
        given, so a runner retrying a batch that landed records nothing twice. The batch is recorded
        whole or not at all.
        """
        if len(events) > MAX_EVENTS_PER_BATCH:
            raise RemoteEventRefusedError(f"a batch holds at most {MAX_EVENTS_PER_BATCH} events")
        refused = sorted({event.type for event in events} & _GATEWAY_EVENTS)
        if refused:
            raise RemoteEventRefusedError(f"a runner cannot report {', '.join(refused)}")
        async with self._uow:
            runner = await self._owned_runner(runner_id, user_id)
            session = await self._runner_session(runner, session_id)
            await self._repos.runners.update(runner, {"last_seen_at": self._clock()})
            sequences = await self._append(session_id, user_id, await self._session_key(session), events)
        self._signals.notify(session_id)
        return sequences

    async def ack_command(
        self, user_id: str, runner_id: str, session_id: str, command_id: str, ack: RunnerCommandAck
    ) -> RemoteCommandReceipt:
        """The first answer stands: answering a command again changes nothing."""
        async with self._uow:
            runner = await self._owned_runner(runner_id, user_id)
            await self._runner_session(runner, session_id)
            command = await self._repos.commands.get_in_session(session_id, command_id)
            if command is None:
                raise RemoteCommandNotFoundError()
            if command.status == RemoteCommandStatus.QUEUED:
                raise RemoteCommandRefusedError("the command was not delivered to this runner yet")
            if command.status == RemoteCommandStatus.CLAIMED:
                failed = ack.status == RemoteCommandStatus.FAILED
                command = await self._repos.commands.update(
                    command,
                    {
                        "status": ack.status,
                        "error": (ack.error or "failed") if failed else None,
                        "finished_at": self._clock(),
                    },
                )
            return _receipt(command)

    async def read_events(
        self, user_id: str, session_id: str, *, after: int = 0, limit: int = MAX_EVENTS_PER_READ
    ) -> RemoteEventPage:
        page, _ = await self._read(user_id, session_id, after=after, limit=limit)
        return page

    async def follow_events(
        self, user_id: str, session_id: str, *, after: int = 0
    ) -> AsyncGenerator[RemoteEvent | None]:
        """The session's events after ``after``, then each one as it is recorded, and ``None`` when
        ``STREAM_KEEPALIVE_S`` passes without one. Ends after a closed session's last event, or after
        ``STREAM_MAX_S``, when a client reconnects from the last sequence it got.

        The session is read before this returns, so one that is not the caller's fails here rather
        than mid-stream. Each check is its own Unit of Work: no connection is held while waiting.
        """
        first = await self._read(user_id, session_id, after=after, limit=MAX_EVENTS_PER_READ)
        return self._follow(user_id, session_id, after, first)

    async def _follow(
        self, user_id: str, session_id: str, cursor: int, first: tuple[RemoteEventPage, RemoteSessionState]
    ) -> AsyncGenerator[RemoteEvent | None]:
        page, state = first
        deadline = self._clock() + timedelta(seconds=STREAM_MAX_S)
        quiet_since = self._clock()
        with self._signals.watch(session_id) as woken:
            while True:
                for event in page.events:
                    yield event
                    cursor = event.sequence
                    if event.type == RemoteEventType.SESSION_CLOSED:
                        return
                now = self._clock()
                if page.events:
                    quiet_since = now
                if len(page.events) < MAX_EVENTS_PER_READ:
                    if state == RemoteSessionState.CLOSED or now >= deadline:
                        return
                    if now - quiet_since >= timedelta(seconds=STREAM_KEEPALIVE_S):
                        yield None
                        quiet_since = now
                    until_keepalive = STREAM_KEEPALIVE_S - (now - quiet_since).total_seconds()
                    await self._wait(woken, min(STREAM_CHECK_S, (deadline - now).total_seconds(), until_keepalive))
                woken.clear()
                try:
                    page, state = await self._read(user_id, session_id, after=cursor, limit=MAX_EVENTS_PER_READ)
                except RemoteSessionNotFoundError:
                    return

    async def _wait(self, woken: asyncio.Event, seconds: float) -> None:
        waits = {asyncio.ensure_future(woken.wait()), asyncio.ensure_future(self._sleep(seconds))}
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in waits:
                wait.cancel()

    async def _read(
        self, user_id: str, session_id: str, *, after: int, limit: int
    ) -> tuple[RemoteEventPage, RemoteSessionState]:
        async with self._uow:
            session = await self._owned_session(session_id, user_id)
            rows = await self._repos.events.list_after(
                session_id, max(after, 0), limit=min(max(limit, 1), MAX_EVENTS_PER_READ)
            )
            state = RemoteSessionState(session.state)
            if not rows:
                return RemoteEventPage(events=[], last_sequence=session.last_sequence), state
            key = await self._session_key(session)
            events = [
                _EVENT.validate_python(
                    {
                        "schema_version": REMOTE_SCHEMA_VERSION,
                        "event_id": row.event_id,
                        "session_id": session_id,
                        "sequence": row.sequence,
                        "type": row.type,
                        "occurred_at": row.occurred_at,
                        "turn_id": row.turn_id,
                        "payload": unseal(
                            key, row.sealed_payload, session_id=session_id, sequence=row.sequence, event_type=row.type
                        ),
                    }
                )
                for row in rows
            ]
            return RemoteEventPage(events=events, last_sequence=session.last_sequence), state

    async def mark_runners_lost(self) -> list[str]:
        """A session in a turn whose runner went offline becomes ``unknown``: nobody can say whether its
        agent still works until the runner reports again. A tool call waiting there expires. Each
        session is checked again under its lock, so one whose runner came back is left alone.
        """
        lost: list[str] = []
        for session_id, user_id in await self._silent_mid_turn():
            async with self._uow:
                session = await self._repos.sessions.lock_owned(session_id, user_id)
                if session is None or session.state not in _MID_TURN:
                    continue
                runner = await self._repos.runners.get_owned(session.runner_id, user_id)
                if (
                    runner is not None
                    and reachability(runner.last_seen_at, self._clock()) != RunnerReachability.OFFLINE
                ):
                    continue
                event = RunnerEvent(
                    event_id=f"evt_{uuid.uuid4().hex}",
                    type=RemoteEventType.SESSION_RUNNER_LOST,
                    occurred_at=self._clock(),
                    payload={},
                )
                await self._append(session_id, user_id, await self._session_key(session), [event])
            lost.append(session_id)
        for session_id in lost:
            self._signals.notify(session_id)
        return lost

    async def _silent_mid_turn(self) -> list[tuple[str, str]]:
        async with self._uow:
            in_turn = await self._repos.sessions.in_turn()
            silent = await self._repos.runners.silent_since(
                {runner_id for _, _, runner_id in in_turn}, self._clock() - OFFLINE_AFTER
            )
        return [(session_id, user_id) for session_id, user_id, runner_id in in_turn if runner_id in silent]

    async def purge_idle(self, retention_days: int) -> int:
        async with self._uow:
            return await self._repos.sessions.delete_idle_since(self._clock() - timedelta(days=retention_days))

    async def _claim(self, user_id: str, runner_id: str) -> list[RunnerCommand]:
        async with self._uow:
            runner = await self._owned_runner(runner_id, user_id)
            await self._repos.runners.update(runner, {"last_seen_at": self._clock()})
            session_ids = await self._repos.sessions.open_ids_on_runner(runner.id)
            claimed = await self._repos.commands.claim_queued(
                session_ids, now=self._clock(), limit=MAX_COMMANDS_PER_POLL
            )
            sessions: dict[str, RemoteSession] = {}
            keys: dict[str, bytes] = {}
            delivered: list[RunnerCommand] = []
            for command in claimed:
                session = sessions.get(command.session_id) or await self._owned_session(command.session_id, user_id)
                sessions[session.id] = session
                kind = RunnerCommandKind(command.kind)
                text = None
                if command.sealed_text is not None:
                    if session.id not in keys:
                        keys[session.id] = await self._session_key(session)
                    text = unseal_text(
                        keys[session.id], command.sealed_text, session_id=session.id, command_id=command.command_id
                    )
                start = kind == RunnerCommandKind.START
                mode = session.mode if start else command.mode
                delivered.append(
                    RunnerCommand(
                        session_id=session.id,
                        command_id=command.command_id,
                        kind=kind,
                        project_id=session.project_id if start else None,
                        agent=session.agent if start else None,
                        model=session.model if start else None,
                        mode=None if mode is None else RemoteSessionMode(mode),
                        text=text,
                        approval_id=command.approval_id,
                    )
                )
            return delivered

    async def _owned_runner(self, runner_id: str, user_id: str) -> RemoteRunner:
        runner = await self._repos.runners.get_owned(runner_id, user_id)
        if runner is None:
            raise RemoteRunnerNotFoundError()
        return runner

    async def _owned_session(self, session_id: str, user_id: str) -> RemoteSession:
        session = await self._repos.sessions.get_owned(session_id, user_id)
        if session is None:
            raise RemoteSessionNotFoundError()
        return session

    async def _runner_session(self, runner: RemoteRunner, session_id: str) -> RemoteSession:
        """A runner reaches only the sessions bound to it."""
        session = await self._repos.sessions.get_owned(session_id, runner.user_id)
        if session is None or session.runner_id != runner.id:
            raise RemoteSessionNotFoundError()
        return session

    async def _session_key(self, session: RemoteSession) -> bytes:
        return await open_session_key(
            self._keys,
            wrapper=session.content_key_wrapper,
            wrapped=session.content_key_wrapped,
            workspace_id=session.workspace_id,
            session_id=session.id,
        )

    async def _check_same_command(
        self, session: RemoteSession, existing: RemoteCommand, command: ClientCommand
    ) -> None:
        same = (
            existing.kind == command.kind
            and existing.approval_id == getattr(command, "approval_id", None)
            and existing.mode == getattr(command, "mode", None)
        )
        if same and isinstance(command, MessageCommand) and existing.sealed_text is not None:
            key = await self._session_key(session)
            sent = unseal_text(key, existing.sealed_text, session_id=session.id, command_id=existing.command_id)
            same = sent == command.text
        if not same:
            raise RemoteCommandIdReusedError()

    def _runner_public(self, runner: RemoteRunner) -> RemoteRunnerPublic:
        return RemoteRunnerPublic(
            id=runner.id,
            label=runner.label,
            reachability=reachability(runner.last_seen_at, self._clock()),
            last_seen_at=runner.last_seen_at,
            agents=[AgentDescriptor.model_validate(agent) for agent in runner.agents],
            projects=list(runner.projects),
        )

    def _session_public(self, session: RemoteSession, runner: RemoteRunner | None) -> RemoteSessionPublic:
        return RemoteSessionPublic(
            id=session.id,
            runner_id=session.runner_id,
            runner_reachability=reachability(None if runner is None else runner.last_seen_at, self._clock()),
            project_id=session.project_id,
            agent=session.agent,
            model=session.model,
            state=RemoteSessionState(session.state),
            mode=RemoteSessionMode(session.mode),
            last_sequence=session.last_sequence,
            created_at=session.created_at,
            updated_at=session.updated_at,
        )

    async def _append(self, session_id: str, user_id: str, key: bytes, events: Sequence[RunnerEvent]) -> list[int]:
        session = await self._repos.sessions.lock_owned(session_id, user_id)
        if session is None:
            raise RemoteSessionNotFoundError()
        known = await self._repos.events.sequences_of(session_id, {event.event_id for event in events})
        state = None if session.last_sequence == 0 else RemoteSessionState(session.state)
        mode = session.mode
        sequence = session.last_sequence
        assigned: list[int] = []
        for event in events:
            if event.event_id in known:
                assigned.append(known[event.event_id])
                continue
            sequence += 1
            try:
                envelope = _EVENT.validate_python(
                    {**event.model_dump(), "session_id": session_id, "sequence": sequence}
                )
            except ValidationError as exc:
                fields = sorted({".".join(str(part) for part in error["loc"][1:]) for error in exc.errors()})
                message = f"{event.type} event {event.event_id}: invalid {', '.join(fields)}"
                raise RemoteEventRefusedError(message) from None
            before, state = state, next_session_state(state, envelope.type)
            await self._record_approval(session_id, envelope)
            if before == RemoteSessionState.WAITING_APPROVAL and state != RemoteSessionState.WAITING_APPROVAL:
                await self._repos.approvals.expire_open(session_id, now=self._clock())
            if isinstance(envelope, SessionModeChanged):
                mode = envelope.payload.mode
            await self._repos.events.add(
                session_id=session_id,
                sequence=sequence,
                event_id=envelope.event_id,
                type=envelope.type,
                turn_id=envelope.turn_id,
                occurred_at=envelope.occurred_at,
                sealed_payload=seal(
                    key,
                    envelope.payload.model_dump(mode="json"),
                    session_id=session_id,
                    sequence=sequence,
                    event_type=envelope.type,
                ),
            )
            known[event.event_id] = sequence
            assigned.append(sequence)
        if state is not None and sequence != session.last_sequence:
            await self._repos.sessions.update(
                session, {"state": state, "mode": mode, "last_sequence": sequence, "updated_at": self._clock()}
            )
        return assigned

    async def _record_approval(self, session_id: str, event: RemoteEvent) -> None:
        if isinstance(event, ApprovalRequested):
            if await self._repos.approvals.exists(session_id, event.payload.approval_id):
                raise RemoteEventRefusedError(f"approval {event.payload.approval_id} was already requested")
            await self._repos.approvals.add(
                session_id=session_id,
                approval_id=event.payload.approval_id,
                turn_id=event.turn_id,
                tool=event.payload.tool,
                requested_at=event.occurred_at,
                expires_at=event.payload.expires_at,
            )
        elif isinstance(event, ApprovalResolved):
            await self._repos.approvals.resolve(
                session_id, event.payload.approval_id, ApprovalOutcome(event.payload.outcome), now=self._clock()
            )
